# 首次发布到 GitHub

本地数据与初始 Git 提交已准备好。此说明本身不代表远端仓库已经创建或上传成功。

在电脑的 PowerShell 中依次执行：

```powershell
Set-Location -LiteralPath 'D:\TFM_proposal\tfm-rsi-NLP-project'
gh auth login --hostname github.com --git-protocol https --web
powershell -ExecutionPolicy Bypass -File .\scripts\publish.ps1
```

第二条命令按提示在浏览器中登录你要使用的 GitHub 账号；已经有效登录时可跳过。脚本按实际登录账号创建公开的 `tfm-rsi-NLP-project`，配置 Git 登录并正常推送 `main`。若有同名私有仓库、未提交改动或远端冲突，脚本会停止，避免误修改；不会强制推送。

首次推送要上传全部数据，终端暂时没有新的输出时先等待，不要重复启动多个推送。最终出现 `Publish verified`，表示远端 `main` 的提交与本地一致。脚本同时输出仓库地址和 ZIP 下载地址；这些地址才是发布成功后可分享的地址。

如果实际登录账号是 `songzipines`，发布后的地址为：

- 仓库：https://github.com/songzipines/tfm-rsi-NLP-project
- 完整 ZIP：https://github.com/songzipines/tfm-rsi-NLP-project/archive/refs/heads/main.zip

组员只下载数据和代码，不需要协作者权限；后续三人都需要提交代码时，再到仓库的 **Settings → Collaborators** 中添加另外两位组员。

组员下载后运行：

```powershell
python scripts/verify_data.py
```

看到 `PASS` 即表示两套数据文件与本次准备的完整清单匹配。
