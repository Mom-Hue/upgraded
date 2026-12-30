# 分类器改进版 v2（最终方案）

在 `分类器/原版_v1/` 基础上的改进版：标签改为「不火 / 中火 / 大火」，输出 0–100 爆款潜力分与「必须解决的问题」，采用固定分组切分完成正式评测。

## 一条命令复现评测

```bash
pip install -r requirements.txt && python evaluate.py
```

生成 `eval_results.json` 与 `predictions_test_locked.csv`，复现最笨基线 Macro-F1 0.2179、最终方案 Macro-F1 0.4281（test_locked 138 条）以及分组审计。

## 试用

```bash
python train.py               # 训练演示模型 model.joblib（仓库已自带，可跳过）
python predict.py "粘贴简介"   # 命令行：潜力分 + 结论 + 必须解决的问题
python web.py                 # 本地网页 http://127.0.0.1:8765
```

Windows 下双击 `启动网页.bat` 自动打开浏览器；不联网、不消耗 Tokens。

## 评测与交付材料

- `MODEL_CARD.md`：模型说明卡；`../评测材料/` 为脱敏后的三份对称材料与极简版
- `split_manifest_600.csv`：与数据分析组一致的按作者分组切分清单（评测脚本依赖）
- `model_output_600.csv`、`eval_manifest_600.csv`：已脱敏为 `S001–S600` 的逐条结果与评测清单
- `盲测20条_人工填写版.xlsx`：供人工盲评（无书名、无热度、无标签）；`盲测20条_答案与模型预测.xlsx` 为对照答案，勿发给盲评人

改进动机、设计思路与完整对照见仓库根目录 `改进报告.md`。
