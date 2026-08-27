# ModelScope 真实 Smoke Test

先安装包：

```bash
pip install -e .
```

推荐把 token 放到环境变量，不要直接写进命令历史。

Windows PowerShell：

```powershell
$env:MODELSCOPE_TOKEN="你的 token"
```

先做不联网检查：

```powershell
reference-classifier-smoke `
  --reference .\refs\backlight.jpg `
  --candidate .\photos\test.jpg `
  --theme-name "逆光" `
  --description "人物正面偏暗，外围有明显轮廓光" `
  --dry-run
```

最省请求的真实测试（1 个主题 + 1 张候选图）：

```powershell
reference-classifier-smoke `
  --reference .\refs\backlight.jpg `
  --candidate .\photos\test.jpg `
  --theme-name "逆光" `
  --description "人物正面偏暗，外围有明显轮廓光"
```

真实多主题测试：

```powershell
reference-classifier-smoke `
  --reference .\refs\backlight.jpg `
  --theme-name "逆光" `
  --description "人物正面偏暗，外围有明显轮廓光" `
  --reference-b .\refs\flash.jpg `
  --theme-name-b "闪光灯" `
  --description-b "人物亮、背景暗，明显直闪感" `
  --candidate .\photos\001.jpg `
  --candidate .\photos\002.jpg `
  --output .\smoke_result.json
```

基础请求量：参考主题数量 + 1 次分类请求。若模型返回格式需要修复，或网络触发重试，实际请求可能增加。
