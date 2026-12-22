# 实验 104 · 103 全量训练

本目录保存实验 103 的全量扩展代码。使用原来的 OneRef MRefM 初始化、448 像素输入、LoRA 和 P 损失，从初始状态训练。保留 103 先导的十轮训练预算，扩大每轮采样量。实验 91 的 384 像素方案保留为独立参照。

## 复现条件

- 准备受信任的 [实验 103](https://github.com/wangqiuZGL/lunwen/tree/research/exp103-mrefm) 运行包及原始数据。服务器工作目录为 /root/exp104，同级 exp103 提供 app、deps、data、init448.pt、run103.py、pins.json 和先导图片。运行环境为 Linux、PyTorch 2.0.0+cu118、支持 BF16 的 NVIDIA GPU，需启用 Python 断言。依赖和源文件须与 pins.json 中的内容一致。
- 先在独立空目录准备当前脚本。进入 /root/exp104，采用 launch.sh 中的 PATH 和 PYTHONPATH。执行下列命令，检查计划摘要和代码版本。任何步骤失败都应先检查原因。不要对已有输出重新生成锁。
- 版本锁 SHA256 为 741fd3a13510c1122b27b9b3b99e9fa00098da6768d5866f3a4590576e061770，采样计划 SHA256 为 408521e51ad9a0dd54f3460f7f7a51c17e3920359fcc8288ab4aee5ebc5c4650。

```bash
set -e
python -u data104.py && echo 0 > data.exit
python -u masks104.py && echo 0 > mask.exit
python -u restore104.py --workers 16
sha256sum plan.json images.json
python - <<'PY'
import json,hashlib,pathlib
p=pathlib.Path
names=['run104.py','restore104.py','data104.py','masks104.py','plan.json','images.json','launch.sh']
lock={k:hashlib.sha256(p(k).read_bytes()).hexdigest() for k in names}
with open('lock.json','x') as f:
    f.write(json.dumps(lock,indent=2))
PY
sha256sum lock.json
echo '741fd3a13510c1122b27b9b3b99e9fa00098da6768d5866f3a4590576e061770  lock.json' | sha256sum -c -
bash launch.sh probe
screen -dmS full104_train bash launch.sh train
```

## 训练和验收

固定种子 95001。每轮覆盖 24,407 张图片，抽取 113,701 次，其中 14,212 个同图四元组。每轮 3,554 步，批量 32，尾批 5。AdamW 峰值学习率为 0.0002，前 1,777 步线性预热，第 28,433 步起为 0.00002。共 35,540 步。训练日志中 Python 时间为 UTC+8，外层 shell 时间为 UTC。

第 2、6、10 轮验证，按 RefCOCO、RefCOCO+、RefCOCOg 三库等权报告 Acc@0.5，预设末轮为终点。另用已知上游同图排除集检查敏感性。只评验证集。将服务器 F104 中相应轮次的 epochNN.json、trainN.json、validationN.json、valN.pt、valN.json 放入本地本目录的 F104。保留项目的 tmp/exp103、实验 102 的子集索引、plan.json 和 lock.json。运行 python verify104.py --epoch 2 逐行比对标注、分母和指标。省略 --epoch 只用 103 历史数据对复核脚本做回归测试。

首步和轮内每 500 步写滚动断点，另存所有轮末断点。若中断，先检查 train.log、train.exit、screen 和显存占用。确认旧任务退出、锁及数据未改，再在同一目录执行 bash launch.sh train，按 F104/latest.json 续训。断点包含可训练参数、优化器、采样位置和随机状态，依赖原冻结主干。首步读回只检查恢复路径，未验证中断前后逐位一致性。完成需同时核验 train.exit 为 0、日志 DONE F104 35540 和三轮验证文件。

GitHub 仅归档脚本、说明和源码摘要。图片、标注、预训练权重和训练结果单独保管。
