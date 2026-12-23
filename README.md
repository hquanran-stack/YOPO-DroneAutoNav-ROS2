# Office 无人机跟踪仿真

## Office 场景中的目标跟踪

[![YOPO 局部轨迹、RGB-D 测距与点云建图预览](docs/demos/yopo.webp)](docs/demos/yopo.mp4)

[查看或下载 MP4 · 27 秒](docs/demos/yopo.mp4)

2026 年 12 月 9 日的两段 Gazebo 录屏。先看追踪机靠近方门时如何调整位置，再观察 YOPO 局部规划过程中目标在相机视野内的变化。左上角为 RGB-D 检测和测距，右上角为 Gazebo 视角，下方为同一时刻的代价地图和融合点云。视频展示仿真过程，未测量 Jetson 板端推理性能。

> **恢复模型**　此仓库保存源码、配置、演示视频和模型校验清单。运行对应功能前，请从本地备份恢复 `tools/office-drone-yolo.onnx`、`tools/office-yopo.onnx`，在仓库根目录运行 `sha256sum -c MODELS.sha256` 核对版本。检测器权重需单独准备。预训练策略的导出方法见下文。仿真记录只描述当时的配置，日志未提交。

仿真模型与部分启动代码基于 [slam-autonav-console](https://github.com/Leonhart999/slam-autonav-console)。第三方组件保留各目录的原许可和作者信息。


工程包含 Gazebo Fortress 办公室、目标四旋翼、追踪四旋翼、FAST-LIVO2、RGB-D 相对定位和 RViz 配置。环境为 Ubuntu 22.04 和 ROS 2 Humble。

## 安装和编译

如果系统还没有 ROS 2 软件源，先按 [ROS 2 Humble 安装文档](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html) 配置 Jammy 软件源。下面的命令在该目录执行。

```bash
sudo apt update
sudo apt install -y ros-humble-ros-base python3-colcon-common-extensions \
  build-essential cmake pkg-config python3-numpy python3-opencv python3-pyqt5 \
  libeigen3-dev libopencv-dev libpcl-dev libfmt-dev libboost-thread-dev \
  ros-humble-pcl-ros ros-humble-pcl-conversions ros-humble-ament-cmake-ros \
  ros-humble-image-transport ros-humble-tf2-geometry-msgs \
  ros-humble-rosidl-default-generators
sudo apt install -y ros-humble-ros-gz libignition-transport11-dev
JOBS=2 ./build.sh --with-gazebo
```

将 Gazebo 留在电脑上时，可省去第二条 apt 安装命令，并在 Jetson 上执行 `JOBS=2 ./build.sh`。编译较慢或内存紧张时可用 `JOBS=1`。

## 启动整套仿真

```bash
./run.sh office
```

默认无窗口，通过 Gazebo 的 EGL 渲染产生 RGB-D 和雷达数据。加 `gui:=true` 可同时打开 Gazebo 和测距窗口。

```bash
./run.sh office gui:=true range_gui:=true
```

遇到 EGL 初始化失败或相机话题没有数据时，可加 `software_rendering:=true` 试用 Mesa 软件渲染。结束时在运行 `run.sh` 的终端按 Ctrl+C，等启动进程退出。启动器也会在它管理的 Gazebo 窗口退出时请求整套仿真退出。

在第二个终端验收，目标四旋翼应位于追踪端的初始视野内。

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 tools/verify_topics.py
```

同机桌面查看和操控命令如下。每条用一个终端并先加载 ROS Humble 环境。缺少工具时安装对应的 `ros-humble-rviz2`、`ros-humble-rqt-image-view` 或 `ros-humble-teleop-twist-keyboard`。

```bash
rviz2 -d "$PWD/tools/fastlivo2-fusion.rviz"
ros2 run rqt_image_view rqt_image_view /camera/image
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/cmd_vel
```

键盘终端中 `i` 前进，`,` 后退，`j` 左转，`l` 右转，`k` 停止水平运动。

## 用 Nav2 跟踪无人机

Jetson 需要安装 `ros-humble-navigation2`、`ros-humble-nav2-bringup` 和
`ros-humble-nav2-regulated-pure-pursuit-controller`。编译后启动：

```bash
cd ~/office-jetson
./run.sh office nav2:=true
```

在图形桌面上，可同时打开 Gazebo、RViz 和 RGB-D 测距窗口：

```bash
./run.sh office nav2:=true gui:=true rviz:=true
```

`gui:=true` 会打开 RGB-D 测距窗口。仅打开测距窗口可用 `range_gui:=true`，
保留 Gazebo 窗口并隐藏测距可用 `range_gui:=false`。窗口显示 YOLO 识别出来的红色四旋翼、
检测置信度，以及 RGB-D 估算的斜距和相对位置。X（前）、Y（左）、Z（上）以追踪端的
`base_link` 为参考，单位为米。数值也通过 `/office_demo/target_relative` 发布。
关闭测距窗口后后台检测继续运行。

无人机检测使用针对办公室场景中无标记机型训练的 `tools/office-drone-yolo.onnx`。
在其他 Ubuntu 22.04 设备上首次运行无人机检测时，如尚未安装 ONNX Runtime，可在项目目录安装：

```bash
python3 -m pip install --target deps/yolo_runtime --no-deps onnxruntime==1.18.1
```

目标机穿过门口和东区的 FPV 方门，绕东区立柱和工作台，再经两道新门进入东侧扩建区。
扩建区新增约 9 × 10 米，设有会议桌、带纹理的工作台、储物架、低柜、白板和立柱。目标机绕过这些物体后穿回西区，绕行北侧隔间并往返穿过西侧练习门。
启动时加 `target_route:=office` 可使用约 53 米的原环线对照。追踪机的水平巡航设定为 1.85 米每秒，弯道和狭窄处根据代价地图和深度净空降速。
标准方门的净开口为 1.72 × 1.72 米，包含实际碰撞几何。
启动时加 `target_route:=simple` 可让目标在起点附近小幅摆动和改变高度。

蓝色追踪机由 Gazebo 的多旋翼动力学驱动。前视 RGB-D 以 640 × 480、25 Hz 的配置采集。启用 Nav2 且目标为无人机时，它用 RGB-D 观测估计目标在 `odom` 中的高度，
垂直速度闭环让机身维持在 0.48–1.12 米高度范围内，并尽量保持比目标中心低 0.20 米。
Nav2 使用仿真里程计和激光滚动代价地图规划水平路线，通过 `/cmd_vel` 给出前进和转向命令。
双无人机默认以 1.25 米的机心距离跟踪，可用 `follow_distance:=1.4` 拉远。飞行节点按两架机体和桨罩的包络，给机体外沿留出 0.30 米的间距。根据实测和短期运动预测限制接近速度，进入缓冲区时若侧向或后方净空已确认，会低速退开。追踪机记住已观测到的落地点，返航经过附近时会保持较高的飞行高度。
跟踪器用最近约 0.55 秒的 RGB-D 三维观测估计目标速度。有实测位置时，导航目标预瞄约 0.58 秒，跟踪路线以 4 Hz 重规划。目标靠近视野边缘时，机头优先朝实测目标方位。原跟踪航点被障碍占据或规划失败时，会在代价地图上尝试同样保留跟踪距离的接近点。
转向时优先沿规划路线飞弧线，路径方向偏差超过约 47° 时，Nav2 优先调整机头。偏航指令上限为 1.80 弧度每秒。触及上限时同步减小前进速度，以维持规划的转弯半径。
超过约 0.28 秒没有可用实测时，追踪机优先沿最近 14 秒内记录的实测航迹飞行，沿路径搜索的速度上限为 1.60 米每秒。飞行中向预测方位小幅转头，无预测时在航向附近左右扫视。
航迹暂时没有可用航点时，最近观测仍在约 0.55 秒内、目标预测在前方且距离足够，可以短时沿当前规划继续飞。
航点按时间顺序向前推进。经过的点和长时间无法到达的点会被跳过。沿航迹搜索时，若前方深度确认有障碍、飞机停滞且后方雷达扫描有净空，追踪机会短暂低速退开再规划。航迹用完后，追踪机围绕最后方位扫描约 5 秒，再悬停等待新的观测。
预测在最后一帧实测后约 0.95 秒失效。RViz 的「失视预测位置」显示有效的虚拟位置。
当预测轨迹从追踪机正上方或下方近距离掠过时，追踪机先制动并维持高度，在能估计水平离开方向时转向重捕。
落地确认使用实测的 RGB-D 数据。
用自动跟踪时请关闭键盘遥控，两个模式共享 `/cmd_vel`。

无人机模式的代价地图将 `odom` 中 0.32–1.35 米高度范围的激光点投影到二维平面。
这一高度带保留门柱，排除方门的高低横杆。Z 轴控制使用独立的目标高度跟踪。
需要切回差速小车加绿箱时，启动命令加 `vehicle:=rover target:=box`。

追踪机的雷达位于机身顶板，相机嵌在机头。TF、RGB-D 相对位置和 FAST-LIVO2 外参由同一份模型的传感器安装位置生成。

### YOPO 三维局部规划

```bash
./run.sh office nav2:=true local_planner:=yopo gui:=true rviz:=true
```

NavFn 的 A* 路线为 YOPO 提供前方航点。YOPO 根据深度图和当前运动状态输出候选末端状态及代价，飞行节点按办公室的速度和高度范围调整轨迹，并逐条检查短程飞行方向的深度净空。
RViz 同时显示蓝色 A* 路线 `/plan` 和紫色 YOPO 局部轨迹 `/office_demo/yopo_path`。有可执行轨迹时，测距窗口显示 `YOPO: local trajectory`。
接近已测量的方门时，YOPO 优先从当前航迹选择开口内最近的安全通道。候选轨迹需要给机身留出与门柱、上下横杆的净空，并能到达门后。采用候选时，测距窗口显示 `PASSING: YOPO through the opening`。候选未通过检查时，飞行节点接管并修正位置。需要查看扩建区全程时可加 `mission:=false`。

`tools/office-yopo.onnx` 从 [YOPO-Simple](https://github.com/TJU-Aerial-Robotics/YOPO/tree/bd8a7f91953cfef9f1aa9a48d7ff0ab7bceee132) 的 `epoch50.pth` 导出，使用与 YOLO 相同的 ONNX Runtime。版权许可见 `tools/office-yopo.LICENSE`。如需重导出，在装有 PyTorch、ONNX、SciPy 和 ruamel.yaml 的环境运行 `python3 tools/export_office_yopo.py <YOPO-Simple目录> tools/office-yopo.onnx`。

### 方位搜索和自主返航

双无人机自动跟踪默认启用搜索与返航任务。目标开始时在追踪机的视野外并悬停，追踪机按
`search_bearing_deg` 指定的大概方位转向并扫描。方位相对于起飞时的机头方向，左转为正。
YOLO 识别到目标并取得有效深度后，目标沿航线移动，追踪机开始累计有有效观测时的水平跟踪路程。
达到 `land_after_m`（默认 30 米）后，目标在远离方门处减速并落到地板上。追踪机通过连续 RGB-D 观测确认目标贴地且位置稳定，
降落阶段，机腹的下视 RGB-D 相机用 YOLO 继续观察落到正下方的目标，追踪机在取得下视目标位置后悬停确认。若发出降落指令 12 秒后仍无法确认，任务会记录 `LANDING_UNCONFIRMED`。
确认或超时后，追踪机使用当前代价地图直接规划到起飞点。直达规划反复失败时，才用飞出时记录的航点分段重规划，并跳过反复失败的中间点。抵达起飞点附近后悬停。目标机留在降落位置。

```bash
./run.sh office nav2:=true gui:=true rviz:=true search_bearing_deg:=-80.0 land_after_m:=30.0
```

RGB-D 窗口显示当前任务阶段，也可订阅 `ros2 topic echo /office_demo/mission_state --qos-durability transient_local`。
加 `mission:=false` 可以运行持续跟踪的完整航线。

### 未知高度的方门

追踪机用实测速度和制动距离计算前方需要检查的深度范围。看到方门的两条橙色横杆后，系统从多帧深度估计实际开口的下沿、上沿、宽度和中心，支持其中一条横杆部分出画。
追踪机保持机头朝向门框。YOPO 模式下优先通过离当前横向位置最近的安全通道，候选轨迹受限时可以用深度和侧向激光辅助横移。Nav2 模式用横移修正中心偏差。备用过门控制的门法向速度上限为 0.80 米每秒，YOPO 候选的水平速度上限为 0.94 米每秒。过门时跟踪路线继续更新，清除门框后接回跟踪。如果新控制指令还在更新，且前方深度确认有净空，追踪机会以较低速度续行最多 0.4 秒。

深度过期、开口无法确认或前方包络内仍有障碍时，追踪机会暂停前进。RGB-D 窗口会显示对准、穿越、通过和等待状态，也可用 `ros2 topic echo /office_demo/gate_status --qos-durability transient_local` 查看。

```bash
./run.sh office nav2:=true gui:=true rviz:=true
```

上面的命令默认打开两个 RViz 窗口。名为 `office-nav2.rviz` 的窗口在 `odom` 坐标系下俯视显示全局和局部代价地图、
Nav2 路径 `/plan`、无人机轮廓和实测目标位置。可在 Displays 面板分别开关两张地图。
名为 `fastlivo2-fusion.rviz` 的窗口在 `camera_init` 坐标系下显示 FAST-LIVO2 彩色融合点云 `/cloud_registered` 和轨迹 `/path`。
可用 `rviz_view:=nav2` 或 `rviz_view:=fusion` 只开对应的一个窗口。

## Jetson 负责定位和测距，电脑负责仿真

在电脑上启动办公室 Gazebo、ROS 桥和点云适配。在两台机器能互相发现 ROS 2 节点的网络上使用相同的 `ROS_DOMAIN_ID`，并使用 `ROS_LOCALHOST_ONLY=0`。电脑应发布 `/clock`、`/points_fastlio`、`/imu`、`/camera/image`、`/camera/depth_image`、`/camera/camera_info`。目标为四旋翼时，在 Jetson 上运行：

```bash
./run.sh processing vehicle:=drone target:=drone
```

电脑端可以用 RViz 看 Jetson 发布的 `/planning_cloud`、`/cloud_registered`、`/path`，用 `ros2 topic echo /office_demo/target_relative` 看测距。两台机器之间的网络需要允许 ROS 2/DDS 通信。使用相同设置时，可运行 `tools/verify_topics.py --processing-only` 验收处理链。

## 源码组成

- `src/sim_robot` 保留办公室、传感器和仿真标定。移植版增加了统一启动入口和显式的渲染选项。
- `src/fast_livo` 基于 LianjunLiu/ROS2-FAST-LIVO2 的提交 `0737fa0`。编译按系统架构使用通用编译选项。
- `src/vikit` 基于 Robotic-Developer-Road/rpg_vikit 的提交 `4b7abc8`。Vikit 使用可安装的 CMake/ament 目标。
- `vendor/Sophus` 基于 Sophus 提交 `de0f8d3`。
- `src/livox_ros_driver2` 提供 FAST-LIVO2 编译需要的 Livox 消息接口。当前点云源是仿真的 VLP-16。

- `src/cv_bridge` 基于 ROS Humble 的 vision_opencv 3.2.1。移植包随板上的 OpenCV 重新编译 C++ 图像桥，避免定位进程同时加载两套 OpenCV。
