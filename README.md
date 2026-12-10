# Still under testing
# Prairie King

<img src="assets/ui/gamepad.png" alt="Prairie King 手柄图标" width="200">

《星露谷物语》草原之王的自动游玩助手。接管后会移动、躲避、射击、收集金币并进入下一关。普通道具的拾取和使用仍待游戏实测。

## 运行要求

- Windows 10/11 x64。
- 《星露谷物语》与 SMAPI。配套模组基于游戏 1.6.15 和 SMAPI 4.5.2 构建。
- 从源码运行时需要 64 位 Python 3.12，并包含 tkinter/Tcl/Tk。

## 安装

1. 安装 SMAPI。如果使用项目内已有的 SMAPI 4.5.2 安装包，运行其中的 `install on Windows.bat` 并按提示选择游戏目录。
2. 将 `build/bridge/PrairieKingStateBridge` 整个文件夹复制到游戏安装目录的 `Mods` 下。确认 `Mods/PrairieKingStateBridge/` 内有 `manifest.json` 和 `PrairieKingStateBridge.dll`。如果手头只有模组源码，先按[开发文档](docs/DEVELOPMENT.md#构建模组)准备安装文件。
3. 如果从源码运行，在项目根目录打开 PowerShell 并安装依赖。

   ```powershell
   python -m pip install -r requirements.txt
   ```

## 使用

1. 通过游戏目录中的 `StardewModdingAPI.exe` 启动游戏。
2. 打开 `PrairieKing.exe`。如果从源码运行，在项目根目录执行 `python main.py`，或双击 `launch.pyw`。屏幕上会出现可拖动的手柄图标。
3. 进入草原之王。提示出现后点 **yes** 接管当前整局，或点 **no** 继续等待。换关、过场和复活沿用本局授权。切出游戏时暂停操作，切回同一局后恢复。
4. 右键手柄可选 **取消** 或 **退出**。取消后可以点击图标再次请求接管。游戏结束、通关或离开小游戏时，本局授权结束。

手柄亮灯表示助手发出了相应的按键。
