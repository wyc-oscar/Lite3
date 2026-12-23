# Lite3 单点仪表巡检

这个项目用绝影 Lite3 的机械臂相机或广角相机观察指针表，估计指针角度，判断它落在黄色、绿色还是红色区域，并保存标注图和检测记录。可以先用本地图片验证算法，再连接机器狗进行实时识别。

适用对象是**正放、黄绿红三色布局固定的圆形表盘**。当前检测半径为 20–60 像素。程序给出色区和图像角度，尚未将角度换算为压力、温度等物理量。单点接近入口为 `approach_gauge.py`，默认只预览，加 `--execute` 才会起立、转向和短步前进。新动作流程已做离线测试，实机距离与停车效果待验证。

## 离线快速开始

在 Linux 终端执行以下命令。合成图测试只需要 Python 3、NumPy 和 OpenCV，无需机器狗、SDK 或现场照片。

```bash
git clone https://github.com/wyc-oscar/Lite3.git
cd Lite3
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy opencv-python
python -B -m unittest -v \
  test_gauge_detector.GaugeTests.test_known_angles \
  test_gauge_detector.GaugeTests.test_missing_pointer_and_boundary \
  test_gauge_detector.GaugeTests.test_plain_circle_is_not_a_gauge
```

看到 `Ran 3 tests` 和 `OK` 即表示测试通过。下面用测试代码生成一张指针朝向 255° 的表盘，并对它运行完整的检测流程。

```bash
mkdir -p demo_input
python -c "import cv2; from test_gauge_detector import synthetic_gauge; cv2.imwrite('demo_input/sample.jpg', synthetic_gauge(255))"
python gauge_detector.py demo_input --out gauge_results
cat gauge_results/results.csv
```

预期状态为 `normal`。打开 `gauge_results/sample_annotated.png`，检查青色指针线是否与原图指针对齐。使用自己的照片时，把 `demo_input` 换成图片目录即可。脚本只读取该目录第一层的小写 `.jpg` 文件，重复使用同一输出目录会覆盖同名结果。

## 如何读懂检测结果

[识别脚本](gauge_detector.py) 先用霍夫圆检测寻找表盘，再检查色带布局，沿圆心向外采样以估计指针方向。图像正右方为 0°，角度沿顺时针增加，正上方为 270°。

| `status` | 含义 | 建议检查 |
| --- | --- | --- |
| `low` | 指针位于黄区，偏低 | 核对指针与黄区边界 |
| `normal` | 指针位于绿区，正常 | 仍需查看复核标记 |
| `high` | 指针位于红区，偏高 | 核对指针与红区边界 |
| `unknown` | 找到表盘，无法可靠判断指针或色区 | 检查反光、遮挡和指针清晰度 |
| `no_gauge` | 未找到符合条件的表盘 | 检查相机视野、表盘大小和方向 |

`results.csv` 中的 `angle_deg` 是指针方向，`x`、`y` 和 `radius` 是以像素计的圆心坐标和半径。即使已经给出色区，若 `needs_review=True` 或图上出现 `REVIEW`，也应查看原图复核。

## 连接 Lite3

真机功能需要感知机上运行兼容的 [Lite3 Dev Server](https://github.com/zmjlucas/lite3-studio)，并在本机 Python 环境中安装对应的 `lite3.sdk`。本项目直接通过 SDK 访问服务，无需另行克隆 `lite3-camera-server`。

建议用 Python 3.12、Git 和带图形桌面的电脑。已有匹配环境的组员可直接激活使用。新环境先在有互联网时安装依赖，再切换机器狗 Wi-Fi。Linux 可沿用上面离线快速开始的环境。Windows PowerShell 在项目根目录执行以下命令，UTF-8 设置可避免中文路径下构建 SDK 时出现 GBK 解码错误。

```powershell
$env:PYTHONUTF8 = '1'
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy opencv-python
```

若 PowerShell 限制激活脚本，可跳过激活，将后续命令中的 `python` 换成 `.\.venv\Scripts\python.exe`。

### 1. 建立连接并核对协议

如果已将感知机配置为 SSH 别名 `lite3-target`，可在单独的终端建立隧道。按实际配置替换别名，若需跳板机，请在 SSH 配置中设置。保持该终端打开。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:8080 lite3-target
```

在第二个终端查看控制和相机协议。Windows PowerShell 可运行 `curl.exe -sS -D - -o NUL http://127.0.0.1:18080/api/status`，Linux 可运行下面的命令。

```bash
python - <<'PYTHON'
from http.client import HTTPConnection

conn = HTTPConnection("127.0.0.1", 18080, timeout=5)
conn.request("GET", "/api/status")
response = conn.getresponse()
print(response.status, response.getheader("X-Lite3-Dev-Protocol"), response.getheader("X-Lite3-Camera-Protocol"))
conn.close()
PYTHON
```

| X-Lite3-Dev-Protocol | X-Lite3-Camera-Protocol | 本项目测试过的 SDK 版本 |
| --- | --- | --- |
| 15 | 3 | 1.0.0 |
| 14 | 2 | 0.14.0 |

第一列应为 HTTP 状态码 `200`，后两列是控制和相机协议。按上表选择一条安装命令。若协议缺失或不匹配，先核对服务端版本。测试两个版本时请使用独立的虚拟环境。

```bash
# 控制 15、相机 3
python -m pip install git+https://github.com/zmjlucas/lite3-studio.git@c2707c8579f24c2afa8da01b7a474db7ff5dc1b2
```

```bash
# 控制 14、相机 2
python -m pip install git+https://github.com/zmjlucas/lite3-studio.git@e8678c54581793114518bba9bb98fafd5add7b4a
```

安装后核对 SDK 版本及协议。

```bash
python -c "import lite3.sdk as s; print(s.__version__, s.PROTOCOL_VERSION, s.CAMERA_PROTOCOL_VERSION)"
python -m pip check
python -B -m unittest -vb test_approach_gauge
```

最后一条命令用合成表盘和模拟控制器检查搜索、对准、短步、障碍暂停与控制释放。无需现场照片和机器狗。若实机返回其他协议组合，请先让实验室确认服务版本。

### 2. 先做只读检查

```bash
python dog_posture.py --status
python live_gauge.py --check
```

自检会分别从机械臂、广角和深度相机读取两帧，检查画面是否更新。成功时，`live_results/<时间戳>/` 中会有三张彩色快照和一张 16 位原始深度图 `depth_raw.png`。深度值为零表示没有有效测量，非零值乘以自检报告中的比例可换算为米。

### 3. 实时观察仪表

固定表盘和相机，分别运行两路识别，比较视野和指针方向。有图形桌面时可在命令末尾加 `--show` 显示预览。

```bash
python live_gauge.py --camera arm --seconds 60
python live_gauge.py --camera wide_angle --seconds 60
```

每轮在独立目录保存 `frames.csv`、`summary.txt`、首帧和状态变化时的标注图。角度偏差 P95 反映本轮读数的波动，评估准确度还需要独立的真实角度标注。旧版相机协议按 JPEG 内容去重，帧序号和帧龄列留空。

## 单点仪表接近

保持第一个终端的 SSH 隧道打开，在第二个终端运行。每轮等上一条命令结束再继续。先用同款表盘和纸箱做只读检查，确认方向与通道判断符合现场情况。

```bash
python align_gauge.py --camera wide_angle --show --seconds 60
python approach_gauge.py --seconds 90
```

1. 移动表盘，核对 `turn_left`、`turn_right` 和 `aligned`。第二个程序用广角画面判断表盘大小，显示 `forward` 或 `arrived`。遮挡已发现的表盘应出现 `wait`。
2. D435i 的 `Depth` 估计前方通道深度。空地应显示 `clear`，纸箱挡住前方近处时应出现 `blocked`。深度缺失会显示 `unknown`。清障后等 `clear_press_r`，现场确认后按小写 `r` 重新检查。持续出现 `waiting_for_frames` 时检查相机更新、网络延迟及协议。
3. 点击图像窗口按 `q` 或 Esc 退出。按键在两次动作之间处理，遇到紧急情况使用现场急停。

**下面的命令会让机器狗动作。** 清空转身和前进区域，准备好急停，全程有人看护。先单独测转向，启动时让表盘偏向一侧。该入口只做对准，不检查深度。

```bash
python align_gauge.py --camera wide_angle --show --execute --seconds 30
```

确认转向、丢失等待和恢复正常后，再测试完整接近。启动时目标不可见会有限左右搜索。两次新观测一致才会动作。遇障后暂停后续动作，清障后需按 `r`。到位、超时或退出会释放控制，现场核实最终姿态。

```bash
python approach_gauge.py --execute --seconds 60
```

每步指令为 0.10 米/秒、0.30 秒，最多 15 步。到位阈值按 1280 像素宽时半径 35.5 像素设置，参考同款表盘约 1 米处的样本。换表盘、机位或场地后先复核到位阈值与深度检测区域。当前遇障停车，自动绕行和到位后生成巡检报告仍待开发。

可选的机械臂相机对准需要先在合适且静止的姿态运行 `python arm_pose_guard.py --record`。本机生成的 `arm_work_pose.json` 只适用于这次标定。单独运行 `python arm_pose_guard.py` 会在任一关节偏差超过 5° 时执行回位并复检。`python align_gauge.py --camera arm --show --execute` 会先执行同样的自检。广角接近流程无需机械臂标定。

## 采集与运动脚本

| 文件 | 用途 |
| --- | --- |
| [collect_gauge_data.py](collect_gauge_data.py) | 在能直接访问相机设备的主机上采集图片。使用 `--dry-run` 时请指定新的空输出目录，以免占位图覆盖样本。 |
| [dog_posture.py](dog_posture.py) | 查询姿态，或经人工确认后发出单次起立、趴下请求。 |
| [hold_gauge.py](hold_gauge.py) | 在交互终端保持站立。参数 `5` 执行一次三路相机检查，参数 `6` 持续用机械臂相机识别。 |
| [reset_estop.py](reset_estop.py) | 经人工确认后复位软件急停并查询状态，不发起起立。 |
| [lite3_stand_walk.py](lite3_stand_walk.py) | 独立的 UDP 运动实验，按时间发送运动命令，缺少姿态反馈。仪表识别流程无需运行它。 |

**真机动作需要全程现场看护。** 站立保持模式在拍照完成后仍会保持站立。在交互终端按小写 `l` 请求趴下，等待终端确认并现场核实姿态。关闭窗口、按 Ctrl+C 或断开网络都不能保证机器狗趴下。出现急停时应先按现场流程排查原因。持续站立的稳定性仍需实机验证。

## 完整离线测试

安装匹配的 SDK 后，在项目根目录运行下列命令。缺少 `dataset54/` 时跳过现场照片回放，Windows 跳过依赖 POSIX 终端的站立菜单测试。要运行全部样本测试，请将实验室原始 `dataset54/` 放到项目根目录并在 Linux 上运行。

```bash
python -B -m unittest discover -vb
```

测试使用本地图片、模拟客户端和本地 HTTP 服务，无需连接机器狗。SDK 0.14.0 缺少帧龄信息，对应测试会跳过。

## 许可证

本项目采用 [MIT 许可证](LICENSE)。
