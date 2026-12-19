# CCFormer 五言下句实验
用 Python 3.12 和 NumPy 运行。所有命令在解压目录内执行。summary.py 另需 pandas。
- python demo.py full 明月照青山 春風入小樓
- python demo.py ramp
- python match.py 进行双联配对与贪心生成测试
- python audit.py 检查上句重复和无共享字配对
- python check.py 数值梯度校验
- python summary.py 汇总八个种子
- python run.py 重训四组并覆盖本地权重与 CSV，使用 8 个 CPU 进程

模型沿用 N04，333929 个存储参数，5009 个候选字。输入上句和最近五个字，预测下句当前字。数据沿用 P19。每个种子 1500 步，批量 128，前 1200 步沿用 C，随后 0.00145。Q 全开，几何输出 h + α(G(h) − h)。full 恒为 1，off 恒为 0，ramp 前 900 步余弦从 0 至 1，cycle 前 900 步从 1 开始两个完整余弦周期，后两种第 900 步起锁定 1。对比 19801 至 19808 八个种子，核对批次摘要。scores 的 acc 用全部位置作分母，未知目标算错，NLL 排除未知目标。swap 循环错位上句，保留下句的真实历史。bootstrap 区间只反映种子波动。
权重为预先指定的 19801。match.py 对留出集去掉含未知字的联，固定打乱并取偶数条。将两上句和两下句原配与交叉配对，以两句条件对数概率之和判别。same final 仅将下句末字相同的两联配成一题。audit.py 从随机配对中筛掉任意上句与任意下句有共同字的题。exact 比较五字贪心生成和唯一原文，不能衡量诗歌质量。数据沿用此前验证划分，未打开最终测试集进行评估。
文件 mixed.csv 为最初试验，动态策略部分计算临时升为双精度。scores.csv 和 curves.csv 已用统一单精度重跑的动态分支替换，恒定策略直接复用。若要重现初版，去掉 experiment.py 中 strength 调用外的 float 转换。
运行 python pair.py 可演示配对，也可在后面依次传入两个上句和两个候选下句。
