# Kanadroute 内置插件：APIConnector

APIConnector 把兼容 **OpenAI Chat Completions**、**OpenAI Responses** 或 **Anthropic Messages** 的上游 LLM 接入 Kanadroute。

本插件按官方插件契约加载，不把标准协议转发写进微内核。微内核继续负责三大入口协议转换、账号池、计费与用量归一；APIConnector 只负责把统一请求转发到用户配置的标准上游，并把对端 usage（含缓存读取/写入）映射回内核。

## 能力概览

- 账号保存 API Key、Base URL 与协议类型
- 模型需手动填写，或在账号页点击「从上游获取」后勾选添加；不会自动嗅探并导入 `/models`
- 回传 prompt/completion/total、缓存读取、缓存写入与 reasoning tokens

## 安装

将本目录放入主仓库 `plugins/apiconnector` 后即可作为内置插件加载。也可打包上传：

```powershell
uv run kanadroute plugin validate .
uv run kanadroute plugin pack . -o dist/apiconnector-1.0.0.zip
```
