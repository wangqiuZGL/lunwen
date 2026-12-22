"""Render the two Experiment 92 evidence figures locally with Pillow on CPU."""
import csv
import json
import os
from functools import lru_cache
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
FONTS = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
S = 2
W = 1360
INK = '#172F46'
BODY = '#334E66'
SUB = '#4D6478'
GRID = '#DFE7EB'
RULE = '#A3B6C4'
TEAL = '#00786F'
COPPER = '#B64A17'
PALE = '#F1F6F8'
STEEL = '#9FB3C5'


@lru_cache(None)
def font(size, weight):
    variable = FONTS / 'NotoSansSC-VF.ttf'
    if variable.exists():
        f = ImageFont.truetype(str(variable), size * S)
        f.set_variation_by_axes([weight])
        return f
    return ImageFont.truetype(str(FONTS / ('msyhbd.ttc' if weight >= 600 else 'msyh.ttc')), size * S)


class Figure:
    def __init__(self, height):
        self.page = Image.new('RGB', (W * S, height * S), 'white')
        self.draw = ImageDraw.Draw(self.page)
        self.labels = []

    def text(self, x, y, content, size=22, weight=450, color=BODY, align='left'):
        f = font(size, weight)
        a, b, c, d = self.draw.textbbox((0, 0), content, font=f)
        x = round(x * S - a - (c - a) * {'left': 0, 'right': 1, 'center': .5}[align])
        y = round(y * S - (b + d) / 2)
        box = (x + a, y + b, x + c, y + d)
        assert box[0] > 0 and box[1] > 0 and box[2] < self.page.width and box[3] < self.page.height, content
        for (l, t, r, bot), name in self.labels:
            if min(r, box[2]) > max(l, box[0]) and min(bot, box[3]) > max(t, box[1]):
                raise ValueError((content, name))
        self.labels.append((box, content))
        self.draw.text((x, y), content, font=f, fill=color)

    def rect(self, x1, y1, x2, y2, color):
        if x2 > x1 and y2 > y1:
            self.draw.rectangle(tuple(round(v * S) for v in (x1, y1, x2, y2)), fill=color)

    def line(self, y, color=GRID):
        self.rect(50, y, W - 50, y + .65, color)

    def header(self, number, title, details):
        self.text(50, 52, title, 35, 720, INK)
        self.text(W - 50, 52, '实验 91    /    图 ' + number, 20, 630, SUB, 'right')
        self.text(50, 104, details, 21, 440, SUB)
        self.line(139, RULE)

    def save(self, stem):
        self.page.save(OUT / (stem + '.png'), dpi=(300, 300))
        self.page.save(OUT / (stem + '.pdf'), resolution=300, quality=98, subsampling=0, title=stem)


def gaps():
    with (ROOT / 'eight_splits.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    panels = [('RefCOCO', 'refcoco_unc', ('val', 'testA', 'testB')),
              ('RefCOCO+', 'refcocoplus_unc', ('val', 'testA', 'testB')),
              ('RefCOCOg', 'refcocog_umd', ('val', 'test'))]
    labels = [(n if i == 0 else '', part, part + '_' + k) for n, k, parts in panels for i, part in enumerate(parts)]
    assert [r['split'] for r in rows] == [k for _, _, k in labels]
    scores = []
    for row in rows:
        exp = float(row['91 edge'])
        gaps = [float(row[method + '-B']) - exp for method in ('OneRef', 'DeCo')]
        assert all(abs(g + float(row['91 minus ' + m])) < 1e-7 for m, g in zip(('OneRef', 'DeCo'), gaps))
        scores.append((exp, *gaps))
    scores.append(tuple(mean(series) for series in zip(*scores)))
    labels.append(('八项均值', '', ''))
    fig = Figure(893)
    fig.header('01', '实验 91 在八个划分上的定位准确率差距',
               '按两篇原论文的分项成绩重算差距。数值为论文准确率减去实验 91 准确率，单位为百分点。')
    fig.text(52, 174, '数据集', 21, 620, INK)
    fig.text(216, 174, '划分', 21, 620, INK)
    fig.text(424, 174, '实验 91 (%)', 21, 620, INK, 'right')
    bars = [(480, 'OneRef-B', TEAL), (918, 'DeCo-B', COPPER)]
    scale = 62
    fig.rect(50, 702, W - 50, 763, PALE)
    for x, name, color in bars:
        fig.text(x, 174, '距 ' + name, 22, 680, color)
        for value in range(6):
            mark = x + value * scale
            fig.text(mark, 217, str(value), 17, 500, SUB, 'center')
            fig.rect(mark, 239, mark + .6, 750, GRID if value else RULE)
    for j, ((dataset, split, _), (value, d1, d2)) in enumerate(zip(labels, scores)):
        y = 265 + j * 58 if j != 8 else 732
        if j in (3, 6):
            fig.line(y - 29)
        if dataset:
            fig.text(52, y, dataset, 22, 640, INK)
        if split:
            fig.text(216, y, split, 22, 460, BODY)
        fig.text(424, y, f'{value:.2f}', 23, 660 if j == 8 else 500, INK, 'right')
        for (x, _, color), gap in zip(bars, (d1, d2)):
            assert 0 <= gap <= 5
            fig.rect(x, y - 8, x + scale * gap, y + 8, color)
            fig.text(x + scale * gap + 12, y, f'{gap:.2f}', 22, 660, color)
    fig.line(785, RULE)
    fig.text(50, 816, '判定标准为预测框与真值框的交并比至少为 0.5。RefCOCOg 使用 UMD 划分。八项均值按划分等权计算。', 19, 420, SUB)
    fig.text(50, 855, '实验 91 取三个边界修正头的平均成绩。OneRef-B 与 DeCo-B 取原论文混合训练结果，未在本地复跑。', 19, 420, SUB)
    fig.save('01-gaps')


def errors():
    clean = json.loads((ROOT / 'scores.json').read_text(encoding='utf-8'))['clean']
    info = list(clean['errors'].values())
    counts = [[round(sum(s['groups'][i][k] for s in info)) for k in (0, 1, 4)] for i in range(3)]
    assert all(0 <= fixed <= cap <= total for total, cap, fixed in counts)
    errors = sum(s['groups'][3][0] for s in info)
    assert sum(r[0] for r in counts) == errors and sum(s['n'] for s in info) == clean['rows']
    fixed = sum(s['groups'][3][4] for s in info)
    lost = sum(s['regress'] for s in info)
    fig = Figure(754)
    fig.header('02', '边界修正的收益集中在判定阈值附近',
               f'内部验证集共 {clean["rows"]:,} 条样本，粗框定位错误 {errors:,} 条。条形长度和右侧数字都表示样本数。')
    fig.text(52, 178, '粗框错误类型', 21, 620, INK)
    cols = [(941, '全部错误', STEEL), (1124, '理论可达', COPPER), (1304, '实际纠正', TEAL)]
    for x, label, color in cols:
        fig.rect(x - 120, 171, x - 104, 187, color)
        fig.text(x, 178, label, 21, 620, INK, 'right')
    x0 = 270
    scale = 487 / 1200
    for value in (0, 300, 600, 900, 1200):
        x = x0 + value * scale
        fig.text(x, 181, f'{value:,}', 17, 480, SUB, 'center')
        fig.rect(x, 208, x + .65, 578, GRID if value else RULE)
    labels = [('命中其他对象', '与目标明显分离'),
              ('接近阈值', '0.3 ≤ 交并比 < 0.5'),
              ('其余低重叠', '交并比 < 0.3')]
    for j, ((label, sub), values) in enumerate(zip(labels, counts)):
        y = 268 + j * 126
        if j:
            fig.line(y - 63)
        fig.text(52, y - 17, label, 23, 650, INK)
        fig.text(52, y + 19, sub, 18, 440, SUB)
        for idx, ((x, _, color), n) in enumerate(zip(cols, values)):
            off = (idx - 1) * 24
            fig.rect(x0, y + off - 7, x0 + n * scale, y + off + 7, color)
            fig.text(x, y, f'{n:,}', 27, 640, color if idx else INK, 'right')
    fig.line(587, RULE)
    fig.text(50, 620, '先分出命中其他对象的错误，再按与目标框的交并比划分剩余样本。判对阈值为 0.5。', 19, 430, SUB)
    fig.text(50, 663, '理论可达假设已知真值，左右边各可移动框宽的 25%，上下边各可移动框高的 25%。该上限不能当作预期收益。', 19, 430, SUB)
    fig.text(50, 706, f'实际纠正数取三个修正头的均值并四舍五入。平均纠正约 {fixed:.0f} 条，同时将约 {lost:.0f} 条原本正确的样本改错。', 19, 430, SUB)
    fig.save('02-errors')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    gaps()
    errors()
