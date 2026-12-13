# Prairie King 自动游玩助手（测试中）

<p align="center">
  <img src="assets/ui/gamepad.png" alt="Prairie King 悬浮手柄图标" width="160">
</p>

这是一款面向《星露谷物语》街机小游戏 **「草原之王的旅程」** 的自动游玩助手。  
它只读取小游戏状态，不会修改存档，也**绝不会在你点击同意（`yes`）前私自按键**。

> 当前仍在测试中，暂未打包为独立 `.exe`，请按下方步骤通过现有项目目录直接运行。

---

## 功能与特性

### 游戏内自动操作

| 能力 | 图标示例 | 说明 |
| :--- | :---: | :--- |
| **走位与射击** | <img src="assets/player/jopk_player_00.png" alt="牛仔角色" width="32"> | 自动识别怪物、弹幕与障碍物，执行移动（`WASD`）与八方向射击（方向键），优先躲避近身威胁。 |
| **收集与升级** | <img src="assets/coin/coin_1.png" alt="1金币" width="24"> <img src="assets/coin/coin_5.png" alt="5金币" width="24"> <img src="assets/item/extra_life.png" alt="额外生命" width="26"> | 自动拾取金币与额外生命，遇到商人时按当前金币自动选购升级，并自动走出口进入下一关。 |
| **道具拾取** | <img src="assets/item/coffee.png" alt="咖啡" width="24"> <img src="assets/item/sheriff_badge.png" alt="警长徽章" width="24"> <img src="assets/item/shotgun.png" alt="霰弹枪" width="24"> <img src="assets/item/nuke.png" alt="核弹" width="24"> <img src="assets/item/smoke_bomb.png" alt="烟雾弹" width="24"> | 支持识别并拾取咖啡、警长徽章、霰弹枪、机枪、车轮、核弹、烟雾弹、墓碑等道具（普通道具的使用时机仍在持续实测优化中）。 |

### 桌面悬浮手柄特性

- **自由拖拽**：启动后在屏幕右上角出现阿比盖尔手柄图标，左键按住可随意拖到不挡视线的位置。
- **按键实时亮灯**：接管时，手柄**左侧十字键亮薄荷绿**表示正在移动（`WASD`），**右侧按钮亮淡黄色**表示正在射击（方向键）或使用道具（空格）。
- **安全可控**：切出游戏窗口自动暂停操作，切回同一局后自动恢复，随时可右键取消接管。

---

## 0 基础安装步骤

### 准备条件

- **系统**：Windows 10 / 11（64 位）
- **游戏**：《星露谷物语》+ **SMAPI**（配套模组基于游戏 `1.6.15` 与 SMAPI `4.5.2` 构建）
- **Python**：64 位 **Python 3.12**（安装时请勾选底部的 **`Add python.exe to PATH`**，并保留默认的 **`tcl/tk and IDLE`**）

### 安装三步走

1. **安装 SMAPI**（已安装过可跳过）  
   若本地项目已自带安装包，运行 `build/tools/smapi-4.5.2/SMAPI 4.5.2 installer/install on Windows.bat`，按提示选择游戏目录即可。

2. **安装配套只读模组**  
   将项目中的 **`build/bridge/PrairieKingStateBridge`** 整个文件夹复制到《星露谷物语》安装目录下的 **`Mods`** 文件夹里。  
   - 放好后打开 `Mods/PrairieKingStateBridge`，能看到 `manifest.json` 和 `PrairieKingStateBridge.dll` 即表示正确。  
   - *若刚克隆源码、本地还没有该文件夹，请先按[开发文档](docs/DEVELOPMENT.md#构建模组)构建模组。*

3. **安装 Python 依赖**  
   在**项目根目录**空白处右键 →「在终端中打开」（或用 PowerShell 进入项目目录），运行：

   ```powershell
   python -m pip install -r requirements.txt
   ```

---

## 使用与接管教程

1. **启动游戏**：双击游戏目录里的 **`StardewModdingAPI.exe`** 打开《星露谷物语》（不要直接点原版图标，否则模组不会加载）。
2. **启动助手**：双击项目根目录的 **`launch.pyw`**，或在根目录终端运行：

   ```powershell
   python main.py
   ```

   屏幕右上角出现阿比盖尔手柄图标即启动成功。
3. **打开街机并确认接管**：进入星之果实餐吧打开「草原之王的旅程」，图标下方会自动弹出询问气泡，按图操作即可：

   <p align="center">
     <img src="docs/images/gamepad_guide.png" alt="进游戏后确认接管教程" width="540">
   </p>

4. **停止或退出**：游戏结束、通关或离开街机时，接管会自动结束；中途想自己操作，随时在图标上点**鼠标右键**，选 **取消**（归还键盘）或 **退出**（关闭助手）。

---

## 常见问题

- **双击 `launch.pyw` 没反应？**  
  改在项目根目录终端运行 `python main.py` 查看提示（通常是还没安装 `requirements.txt`，或安装 Python 时漏勾了 `Add python.exe to PATH`）。
- **点了 `yes` 但角色不动？**  
  请确认游戏窗口位于最前台，且是通过 `StardewModdingAPI.exe` 启动并正确放入了 `Mods/PrairieKingStateBridge`。
- **想了解模组构建、打包 EXE 或强化学习训练？**  
  进阶说明请查看[开发文档](docs/DEVELOPMENT.md)。
