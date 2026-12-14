"""Single-target crop integrity repair. Does not modify saved native source."""
import random
import torch


def keeps_target_center(box, region):
    """Box is xyxy; region follows torchvision (top, left, height, width)."""
    if box.shape != (4,) or not bool(torch.isfinite(box).all()):
        raise ValueError('Expected one finite xyxy target')
    if not bool((box[2:] > box[:2]).all()):
        raise ValueError('Source target must have positive width and height')
    top, left, height, width = region
    if height <= 0 or width <= 0:
        raise ValueError('Crop dimensions must be positive')
    cx, cy = (box[:2] + box[2:]) / 2
    return bool((left < cx) & (cx < left+width) &
                (top < cy) & (cy < top+height))


class TargetPreservingRandomSizeCrop:
    def __init__(self, min_size, max_size, native_crop, max_try=20,
                 crop_sampler=None):
        if min_size <= 0 or max_size < min_size or max_try != 20:
            raise ValueError('Expected positive native crop sizes and exactly20 attempts')
        self.min_size = min_size
        self.max_size = max_size
        self.max_try = max_try
        self.native_crop = native_crop
        self.crop_sampler = crop_sampler

    def __call__(self, input_dict):
        if 'pair_boxes' in input_dict:
            raise ValueError('Single-target78 crop does not support legacy pair_boxes')
        image, box = input_dict['img'], input_dict['box']
        # Validate even when all proposals are eventually rejected.
        keeps_target_center(box, (0, 0, image.height, image.width))
        if self.crop_sampler is None:
            from torchvision.transforms import RandomCrop
            sampler = RandomCrop.get_params
        else:
            sampler = self.crop_sampler
        for _ in range(self.max_try):
            width = random.randint(self.min_size, min(image.width, self.max_size))
            height = random.randint(self.min_size, min(image.height, self.max_size))
            region = sampler(image, [height, width])
            if not keeps_target_center(box, region):
                continue
            cropped_image, cropped_box, cropped_mask = self.native_crop(
                image, box, region, input_dict.get('obj_mask'))
            if not bool(torch.isfinite(cropped_box).all()) or not bool(
                    (cropped_box[2:] > cropped_box[:2]).all()):
                raise AssertionError('Accepted crop lost positive target area')
            input_dict['img'] = cropped_image
            input_dict['box'] = cropped_box
            if 'obj_mask' in input_dict:
                input_dict['obj_mask'] = cropped_mask
            return input_dict
        return input_dict
