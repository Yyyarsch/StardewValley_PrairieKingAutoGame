# Prairie King 自动游玩助手（测试中）

<p align="center">
  <img src="assets/ui/gamepad.png" alt="Prairie King 悬浮手柄图标" width="170">
</p>

这是一款面向《星露谷物语》街机小游戏 **「草原之王的旅程」** 的自动游玩助手。  
启动后会在桌面出现一只拿着手柄的阿比盖尔悬浮图标——**只有你亲手点击「yes」同意后，它才会开始帮你操作**，不会私自乱按键盘，也不会修改游戏存档。

> 当前项目仍在持续测试中，暂未打包为独立的 `.exe` 程序，请按下方说明通过现有目录直接运行。

---

## 主要功能

| 类别 | 图标示例 | 说明 |
| :--- | :---: | :--- |
| **自动走位与射击** | <img src="assets/player/jopk_player_00.png" alt="牛仔角色" width="32"> | 自动识别怪物、弹幕和障碍物，控制移动（`WASD`）与八方向射击（方向键），优先躲避近身危险。 |
| **收集金币与生命** | <img src="assets/coin/coin_1.png" alt="1金币" width="24"> <img src="assets/coin/coin_5.png" alt="5金币" width="24"> <img src="assets/item/extra_life.png" alt="额外生命" width="26"> | 清怪过程中及过关前会自动捡取地上的金币和额外生命，遇到商人时会根据金币自动选购升级并进入下一关。 |
| **识别强化道具** | <img src="assets/item/coffee.png" alt="咖啡" width="24"> <img src="assets/item/sheriff_badge.png" alt="警长徽章" width="24"> <img src="assets/item/shotgun.png" alt="霰弹枪" width="24"> <img src="assets/item/nuke.png" alt="核弹" width="24"> <img src="assets/item/smoke_bomb.png" alt="烟雾弹" width="24"> | 支持拾取咖啡、警长徽章、霰弹枪、机枪、车轮、核弹、烟雾弹、墓碑等掉落物并按空格使用（普通道具的使用时机仍在持续实测优化中）。 |

---

## 界面与图标怎么看？

<img src="docs/images/gamepad_guide.png" alt="悬浮手柄与确认接管图解" width="100%">

- **随时可拖动**：用鼠标左键按住阿比盖尔图标，就能拖到屏幕任意角落不挡视线。
- **看灯知操作**：接管时，手柄**左侧十字键亮薄荷绿**表示正在移动，**右侧按钮亮淡黄色**表示正在射击或使用道具。
- **随时能叫停**：在图标上点**鼠标右键**，选 **取消** 会立刻把键盘还给你，选 **退出** 则关闭助手。

---

## 0 基础安装步骤

### 准备条件

- **系统**：Windows 10 / 11（64 位）
- **游戏**：《星露谷物语》+ **SMAPI**（模组加载器；配套模组基于游戏 `1.6.15` 与 SMAPI `4.5.2` 构建）
- **Python**：64 位 **Python 3.12**（因尚未打包 `.exe`，目前需要用 Python 启动）
  - 安装 Python 时，请勾选底部的 **`Add python.exe to PATH`**，并保持默认勾选 **`tcl/tk and IDLE`**。

### 安装三步走

1. **安装 SMAPI**（已装过可跳过）  
   如果本地项目已包含安装包，直接双击 `build/tools/smapi-4.5.2/SMAPI 4.5.2 installer/install on Windows.bat`，按窗口提示选择你的《星露谷物语》安装目录即可。

2. **安装配套只读模组**  
   将本项目里的 **`build/bridge/PrairieKingStateBridge`** 整个文件夹，复制到游戏安装目录下的 **`Mods`** 文件夹里。  
   - **怎么确认放对了**：打开游戏目录里的 `Mods/PrairieKingStateBridge`，里面应该能看到 `manifest.json` 和 `PrairieKingStateBridge.dll`。  
   - *如果从源码仓库刚下载、本地还没有 `build/bridge/PrairieKingStateBridge`，请先按[开发文档](docs/DEVELOPMENT.md#构建模组)构建模组。*

3. **安装 Python 依赖**  
   在**本项目根目录**空白处右键 → 点击「在终端中打开」（或打开 PowerShell 并 `cd` 到项目目录），粘贴并回车运行：

   ```powershell
   python -m pip install -r requirements.txt
   ```

---

## 怎么使用？

1. **启动游戏**：双击游戏目录里的 **`StardewModdingAPI.exe`** 打开《星露谷物语》（不要直接点原版游戏图标，否则模组不会生效）。
2. **启动助手**：回到本项目根目录，**双击 `launch.pyw`**；或者在项目根目录终端运行：

   ```powershell
   python main.py
   ```

   桌面右上角出现阿比盖尔手柄图标即启动成功。
3. **进入小游戏并同意接管**：走进星之果实餐吧，打开「草原之王的旅程」街机。图标旁会自动弹出气泡 `Prairie King suspected. Take over?`：
   - 点 **yes**：助手接管这一整局（换关、过场、复活都会继续；切到其他窗口会自动暂停，切回游戏自动恢复）。
   - 点 **no**：先自己玩；之后想让它接管时，**左键点一下图标**即可再次弹出询问。
4. **结束接管**：游戏结束、通关或离开街机时会自动停止接管；中途想接手，随时**右键图标 → 取消**即可。

---

## 常见问题

- **双击 `launch.pyw` 没反应？**  
  请改为在项目根目录打开终端运行 `python main.py`，终端会直接显示具体原因（常见原因是未运行 `pip install -r requirements.txt`，或安装 Python 时漏勾了 `Add python.exe to PATH`）。
- **点了 `yes` 但游戏里角色不动？**  
  请确认游戏窗口处于最前台，且是通过 `StardewModdingAPI.exe` 启动并正确放入了 `Mods/PrairieKingStateBridge`。
- **想了解模组构建、打包 EXE 或强化学习训练？**  
  进阶内容与技术细节请查看[开发文档](docs/DEVELOPMENT.md)。
