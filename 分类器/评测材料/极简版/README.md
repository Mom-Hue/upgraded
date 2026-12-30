# 番茄小说简介爆款预测器 · 分类器

## 一条命令复现评测结果

```bash
pip install -r requirements.txt && python evaluate.py
```

运行后生成 `eval_results.json` 与 `predictions_test_locked.csv`，包含最笨基线、最终方案、二分类对照与分组审计结果。

## 运行与试用

```bash
python train.py               # 在 600 条样本上训练演示模型 model.joblib
python predict.py "粘贴简介"   # 命令行预测并输出潜力分与硬伤
python web.py                 # 启动本地网页 http://127.0.0.1:8765
```

Windows 下双击 `启动网页.bat` 可直接打开网页；无需联网、不消耗 Tokens。

## 项目与分工

- 项目名称：番茄小说简介爆款预测器
- 对标岗位：番茄小说文字编辑 / 小说编辑（需要有网感），招聘信息来源：BOSS直聘
- 莫婷雯 P251012400：分类器建模、评测、网页
- 萱若雪 P251012368：数据分析、分组切分、数据卡
