# JPEG-ESIS 标准 JPEG 份额版

安装 Python 依赖后，在项目目录运行以下命令。样例使用自定义量化表、固定两个核心参与者与三段 AC 恢复。

~~~powershell
python -m pip install numpy opencv-python Pillow
python "JPEGShamir((t,s),k1,k2,n).py"
python -m unittest discover -s test -v
~~~

在入口文件的 testJPEGEncryption 中设置门限、图片、游程与 DC 开关、量化倍率和 AC 分段。默认结果目录在 rst/standard_jpeg 下。

shares/shadow*.jpeg 是可分发的 8 位基线 JPEG 份额，采用 4:4:4 采样。普通 JPEG 解码器可以打开这些文件。恢复时将选定的原始 JPEG 文件与同一实验的公开参数 scheme.json 放在一起，JPEG-ESIS 从扫描数据读取 DC 和 AC 份额。JPEG 的 APP15 段携带实验标识、原始幅值类别及可选的游程份额。开启游程共享时，JPEG 扫描使用合法的游程布局，恢复程序先从 APP15 取出游程份额，再恢复原始 AC 位置和幅值。

从已生成的份额恢复图像时，可使用以下接口。样例压缩包中的 examples 目录已包含两组可重构文件。

~~~python
from fused_progressive import recover_experiment

recover_experiment("examples/LenaRGB_rl0_dc1", [1, 2, 5, 6, 7, 8])
~~~

兼容性验证针对 8 位基线 JPEG 文件格式。方案允许幅值补齐、Huffman 类别调整以及 APP15 元数据，因此应单独报告存储开销。恢复依赖原始分发字节，另存、重编码或清理 APP15 可能破坏恢复。精确恢复的比较基准为同一量化流程，输出图可用 PNG 比较像素。
