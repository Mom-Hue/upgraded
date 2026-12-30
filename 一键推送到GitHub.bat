@echo off
chcp 65001 >nul
cd /d "E:\AI工作\upgraded-sync"
echo ============================================
echo   推送已整理好的提交到 Mom-Hue/upgraded
echo ============================================
echo 当前准备推送的提交：
git log --oneline origin/main..HEAD
echo.
echo 若提示 Invalid username or token，请先更新凭据：
echo   1) 控制面板 - 用户账户 - 凭据管理器 - Windows 凭据
echo      删除 git:https://github.com
echo   2) 生成 GitHub 细粒度令牌，授权 Mom-Hue/upgraded 的 Contents: Read and write
echo   3) 重新运行本脚本，用户名填 Mom-Hue，密码粘贴新令牌
echo.
git push origin main
if errorlevel 1 (
  echo.
  echo 推送失败。请按上面 3 步更新令牌后重试，或把 E:\AI工作\upgraded-整理完成.zip 手动上传到仓库。
  pause
  exit /b 1
)
echo.
echo 推送成功：https://github.com/Mom-Hue/upgraded
pause
