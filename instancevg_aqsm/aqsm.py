"""AQSM from InstanceVG commit 92591fb (MIT, see LICENSE-InstanceVG.txt).

Source: instancevg/models/heads/uni_gref_deformable_head.py.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .mlp import MLP
from .position_embedding import PositionEmbeddingSine, PositionEmbeddingSine1D
from .transformer import DetrTransformerDecoder


class AQSM(nn.Module):
    def __init__(
        self,
        hidden_channels=256,
        num_queries=10,
        dist_guided_query_select_params={"enable": True, "W_dist": 0.1},
        score_text_select=False,
    ):
        super(AQSM, self).__init__()
        self.score_text_select = score_text_select
        self.num_queries = num_queries
        self.query_embed = nn.Embedding(num_queries, hidden_channels)
        self.position_embedding_1d = PositionEmbeddingSine1D(
            num_pos_feats=hidden_channels // 2,
            temperature=10000,
            normalize=True,
        )
        self.position_embedding = PositionEmbeddingSine(
            num_pos_feats=hidden_channels // 2,
            temperature=10000,
            normalize=True,
        )
        self.T2I_decoder = DetrTransformerDecoder(
            embed_dim=hidden_channels,
            num_heads=8,
            attn_dropout=0.1,
            feedforward_dim=512,
            ffn_dropout=0.1,
            num_layers=1,
            return_intermediate=False,
            post_norm=True,
        )
        self.dist_guided_query_select_params = dist_guided_query_select_params
        self.mlp = MLP(hidden_channels * 2, hidden_channels, hidden_channels, 3)

    def x_mask_pos_enc(self, x, img_shape):
        batch_size = x.size(0)
        input_img_h, input_img_w = img_shape
        x_mask = x.new_ones((batch_size, input_img_h, input_img_w))
        for img_id in range(batch_size):
            img_h, img_w = img_shape
            x_mask[img_id, :img_h, :img_w] = 0

        x_mask = F.interpolate(x_mask.unsqueeze(1), size=x.size()[-2:]).to(torch.bool).squeeze(1)
        x_pos_embeds = self.position_embedding(x_mask)
        return x_mask, x_pos_embeds

    def text_pooler(self, lan_feat, lan_mask):
        lan_feat_pooler = torch.cat(
            list(
                map(
                    lambda feat, mask: torch.max(feat[mask, :], dim=0, keepdim=True)[0],
                    lan_feat,
                    lan_mask.bool(),
                )
            )
        )
        return lan_feat_pooler

    def text_selector(self, lan_feat, lan_mask, select_num=10):
        # lan_feat: shape (B, 50, C)
        # lan_mask: shape (B, 50)
        B, L, C = lan_feat.shape
        # Step 1: 通过 lan_mask 选出有效的 lan_feat
        lan_mask_expanded = lan_mask.unsqueeze(-1).expand(-1, -1, C)  # Shape: (B, 50, C)
        # 只保留有效位置的特征
        valid_lan_feat = lan_feat * lan_mask_expanded  # Shape: (B, 50, C)
        # 计算每个特征向量的 L2 范数作为分数
        # scores = valid_lan_feat.norm(dim=-1)  # Shape: (B, 50)
        scores = valid_lan_feat.mean(dim=-1)
        # 计算每个 batch中有效特征的数量
        valid_counts = lan_mask.sum(dim=1)  # Shape: (B,)
        # 初始化用于存储选择的特征和对应的 mask 的 tensor
        selected_lan_feat = torch.zeros((B, select_num, C), dtype=lan_feat.dtype, device=lan_feat.device)
        selected_mask = torch.zeros((B, select_num), dtype=lan_mask.dtype, device=lan_mask.device)
        # Step 2: 通过 topk 选出 select_num 个 lan_feat
        for i in range(B):
            valid_num = valid_counts[i].item()
            if valid_num >= select_num:
                # 如果有效特征数大于等于 select_num，则直接选择 topk
                _, topk_indices = torch.topk(scores[i, :valid_num], select_num)
                selected_lan_feat[i] = valid_lan_feat[i, topk_indices]
                selected_mask[i] = 1  # 所有选择的特征都是有效的
            else:
                # 否则选择所有有效特征，并重复补足 select_num
                selected_lan_feat[i] = valid_lan_feat[i, :select_num]
                selected_mask[i, :valid_num] = 1  # 标记有效特征
        return selected_lan_feat, selected_mask

    def point_selector(self, matrix, num_points, W_dist=0.1):
        matrix = matrix.sigmoid()
        batchsize, h, w = matrix.shape
        # 创建所有点的列表 (i, j)
        points = torch.tensor([(i, j) for i in range(h) for j in range(w)], dtype=torch.float32).to(matrix.device)
        # 初始化结果列表
        results = torch.zeros(batchsize, num_points, dtype=torch.int64, device=matrix.device)
        # 1. 首先选择每个 batch 中得分最高的点
        max_score_indices = torch.argmax(matrix.view(batchsize, -1), dim=1)
        max_points = torch.stack((max_score_indices // w, max_score_indices % w), dim=1).float()  # (batchsize, 2)
        # 将选出的点加入结果中，并从 points 中移除
        results[:, 0] = max_score_indices
        added_points = max_points.unsqueeze(1)  # (batchsize, 1, 2)
        # 剩余的点
        remaining_points = points.unsqueeze(0).repeat(batchsize, 1, 1)  # (batchsize, num_points, 2)
        mask = torch.ones(batchsize, h * w, dtype=torch.bool, device=matrix.device)
        mask.scatter_(1, max_score_indices.unsqueeze(1), False)
        # 更新 remaining_points，移除已选择的点
        mask_reshaped = mask.view(batchsize, h, w)
        remaining_points = (
            torch.stack(
                torch.meshgrid(torch.arange(h, device=matrix.device), torch.arange(w, device=matrix.device)),
                dim=-1,
            )
            .view(-1, 2)
            .unsqueeze(0)
            .repeat(batchsize, 1, 1)
        )
        remaining_points = remaining_points[mask_reshaped.view(batchsize, -1)].view(batchsize, -1, 2)
        # 2. 迭代选择其余点
        for i in range(1, num_points):
            # 计算所有剩余点到已选点的最小距离
            dists = (
                torch.cdist(remaining_points.float(), added_points).min(dim=2).values
            )  # (batchsize, num_remaining_points)
            # 综合考虑得分和距离，计算每个点的综合评分
            scores = matrix.view(batchsize, -1).masked_select(mask).view(batchsize, -1)
            combined_scores = scores + W_dist * dists / np.sqrt(h * h + w * w)
            # 找到综合得分最高的点
            best_idx = combined_scores.argmax(dim=1)
            best_point = remaining_points[torch.arange(batchsize), best_idx]  # (batchsize, 2)
            # 更新结果
            flat_indices = mask.nonzero(as_tuple=False).view(batchsize, -1, 2)
            results[:, i] = flat_indices[torch.arange(batchsize), best_idx, 1]  # 获取每个 batch 中的最佳点索引
            # results[:, i] = mask.nonzero(as_tuple=False).view(batchsize, h * w)[torch.arange(batchsize), best_idx]
            # 将选出的点加入 added_points 中
            added_points = torch.cat((added_points, best_point.unsqueeze(1)), dim=1)
            # 更新 mask，移除已选点
            mask.scatter_(1, results[:, i].unsqueeze(1), False)
            # 更新 remaining_points，移除已选择的点
            mask_reshaped = mask.view(batchsize, h, w)
            remaining_points = (
                torch.stack(
                    torch.meshgrid(torch.arange(h, device=matrix.device), torch.arange(w, device=matrix.device)),
                    dim=-1,
                )
                .view(-1, 2)
                .unsqueeze(0)
                .repeat(batchsize, 1, 1)
            )
            remaining_points = remaining_points[mask_reshaped.view(batchsize, -1)].view(batchsize, -1, 2)
        return results

    def forward(self, text_feat, text_mask, img_feat, image_padding=None):
        b, c, h, w = img_feat.shape
        # *
        if self.score_text_select:
            selected_text_feat, selected_mask = self.text_selector(
                text_feat, 1 - text_mask, select_num=self.num_queries
            )
        else:
            # selected_text_feat = text_feat[:, :10]
            # selected_mask = text_mask[:, :10]
            selected_text_feat = torch.topk(text_feat, self.num_queries, dim=1)[0]
            selected_mask = torch.ones_like(text_mask[:, : self.num_queries])
        text_feat_input = selected_text_feat.transpose(0, 1)
        target = torch.zeros_like(text_feat_input)
        if image_padding is None:
            img_masks, pos_embed = self.x_mask_pos_enc(img_feat, img_feat.shape[-2:])
        else:
            img_masks = image_padding.bool()
            pos_embed = self.position_embedding(img_masks)
        img_feat_input = img_feat.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
        query_embed, attn_map = self.T2I_decoder(
            query=target,
            key=img_feat_input,
            value=img_feat_input,
            key_pos=pos_embed,
            query_pos=text_feat_input,
            key_padding_mask=img_masks.flatten(1).bool(),
        )
        text_feat = query_embed[-1].transpose(0, 1)
        # filterd_topk_textfeat, filtered_topk_inds = torch.topk(text_feat, self.num_queries, dim=1)
        global_attn_map = self.text_pooler(attn_map[-1], selected_mask)
        if not self.dist_guided_query_select_params["enable"]:
            pos_inds = torch.topk(global_attn_map, self.num_queries, dim=-1)[1]
        else:
            pos_inds = self.point_selector(
                global_attn_map.reshape(b, h, w).masked_fill(img_masks, float("-inf")),
                self.num_queries,
                self.dist_guided_query_select_params["W_dist"],
            )
        img_feat_ = img_feat.flatten(2).transpose(1, 2)  #  (B, HxW, C)
        pos_inds_ = pos_inds.flatten(1).unsqueeze(-1).expand(-1, -1, c)  #  (B, 50 * 5)
        pos_feat = torch.gather(img_feat_, 1, pos_inds_)
        pos_points = torch.stack((((pos_inds % w).float() + 0.5) / w, ((pos_inds // w).float() + 0.5) / h), dim=-1)
        pos_feat = self.mlp(torch.concat((text_feat, pos_feat), dim=-1))

        return (
            pos_feat,
            pos_points,
            global_attn_map.reshape(b, h, w),
            attn_map[-1].reshape(b, self.num_queries, h, w),
        )
