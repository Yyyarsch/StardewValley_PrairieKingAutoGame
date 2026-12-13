# Prairie King 自动游玩助手 v1.0

<p align="center">
  <img src="assets/ui/gamepad.png" alt="Prairie King 悬浮手柄图标" width="160">
</p>

这是一款面向《星露谷物语》街机小游戏 **「草原之王的旅程」** 的自动游玩助手。  
它只读取小游戏状态，不会修改存档，也**绝不会在你点击同意（`yes`）前私自按键**。

Windows 64 位发布包 `PrairieKing-v1.0-win-x64.zip` 包含桌面助手、战术模型和只读模组。使用发布版无需安装 Python。

[查看版本更新日志与已知问题](CHANGELOG.md)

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

## 安装发布版

### 准备条件

- **系统**：Windows 10 / 11（64 位）
- **游戏**：《星露谷物语》+ **SMAPI 4.0.0 或以上**。游戏更新后，助手会检查只读桥提供的状态是否兼容。

### 首次安装

1. 从右侧 **Releases** 下载发布压缩包并完整解压，运行 `PrairieKing.exe`，无需安装 Python。保持同目录下的 `models` 文件夹不删除即可启用 AI 模型（缺失或不兼容时自动使用内置规则）。
2. 如缺少 SMAPI 或配套模组，会自动弹出「环境检查」窗口：确认游戏目录并关闭游戏，点击 **「一键补全」**。缺少 SMAPI 4.0 或更高版本时，按官方安装器提示完成安装；助手也会自动安装配套只读模组，全部通过后自动进入悬浮手柄。
3. **配置 Steam 启动 SMAPI（推荐，可正常跳 Steam 成就）**：装好 SMAPI 后，在游戏文件夹里右键 `StardewModdingAPI.exe` 复制完整路径（Win10 按住 `Shift` 再右键）；打开 Steam，右键 **Stardew Valley → 属性 → 通用 → 启动选项**，粘贴路径并在末尾空一格加上 `%command%`（只需配一次）：

   ```text
   "你的游戏目录\StardewModdingAPI.exe" %command%
   ```

   关闭属性窗口后，以后直接从 Steam 点「开始游戏」就会自动通过 SMAPI 启动。

### 从源码运行（可选）

建议使用 64 位 Python 3.10–3.13，安装时保留 Tcl/Tk。按[开发文档](docs/DEVELOPMENT.md#构建模组)构建只读模组并按上面的步骤安装。在项目根目录运行以下命令。

```powershell
python -m pip install -r requirements.txt
python main.py
```

---

## 使用与接管教程

1. **启动游戏**：按上面配好 Steam 启动选项后，直接从 Steam 点「开始游戏」即可通过 SMAPI 启动（若不使用 Steam，则双击游戏目录里的 **`StardewModdingAPI.exe`**；不要直接点原版游戏图标，否则模组不会加载）。
2. **启动助手**：双击 **`PrairieKing.exe`**，屏幕右上角会出现手柄图标。源码版也可以双击 `launch.pyw`。
3. **打开街机并确认接管**：进入星之果实餐吧打开「草原之王的旅程」，图标下方会自动弹出询问气泡，按图操作即可：

   <p align="center">
     <img src="docs/images/gamepad_guide.png" alt="进游戏后确认接管教程" width="540">
   </p>

4. **停止或继续接管**：游戏结束、通关或离开街机时，接管会自动结束；中途可随时在图标上点**鼠标右键**，选 **Cancel**（关闭菜单）、**Resume Takeover**（继续接管当前局）、**Stop Takeover**（取消接管并归还键盘）或 **Exit**（退出助手）。

---

## 常见问题

- **双击 `launch.pyw` 没反应？**  
  改在项目根目录终端运行 `python main.py` 查看提示（通常是还没安装 `requirements.txt`，或安装 Python 时漏勾了 `Add python.exe to PATH`）。
- **点了 `yes` 但角色不动？**  
  请确认游戏窗口位于最前台，且是通过 `StardewModdingAPI.exe` 启动并正确放入了 `Mods/PrairieKingStateBridge`。
- **想了解模组构建、打包 EXE 或强化学习训练？**  
  进阶说明请查看[开发文档](docs/DEVELOPMENT.md)。
