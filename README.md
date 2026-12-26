# Kanadroute 示例插件：APIConnector

APIConnector 把兼容 **OpenAI Chat Completions**、**OpenAI Responses** 或 **Anthropic Messages** 的上游 LLM 接入 Kanadroute。

独立仓库：[KanadrouteProject/kanadroute-plugin-apiconnector](https://github.com/KanadrouteProject/kanadroute-plugin-apiconnector)

本仓库同时作为 [Kanadroute 主仓库](https://github.com/KanadrouteProject/Kanadroute) 的 Git submodule，挂载路径为 `plugins/apiconnector`。

本插件按官方插件契约加载，不把标准协议转发写进微内核。微内核继续负责三大入口协议转换、账号池、计费与用量归一；APIConnector 只负责把统一请求转发到用户配置的标准上游，并把对端 usage（含缓存读取/写入）映射回内核。

## 能力概览

- 区域：`default`
- 认证：API Key（PAT）
- 账号保存 API Key、Base URL 与协议类型
- 模型需手动填写，或在账号页点击「从上游获取」后勾选添加；不会自动嗅探并导入 `/models`
- 回传 prompt/completion/total、缓存读取、缓存写入与 reasoning tokens
- 插件图标：根目录 `icon.svg`

## 安装到 Kanadroute

在已安装 Kanadroute 的环境中执行：

```powershell
uv run kanadroute plugin validate .
uv run kanadroute plugin pack . -o dist/apiconnector-1.0.0.zip
```

以 `Root` 登录控制台 →「插件中心」→「上传插件包 (.zip)」。热加载成功后，即可在「上游账号池」管理本插件账号。

主仓库已通过 Git submodule 挂载本仓库到 `plugins/apiconnector`。克隆主仓库后执行 `git submodule update --init --recursive`，即可作为内置插件加载。

## 使用说明

1. 打开「上游账号池」，选择 APIConnector。
2. 填写 Base URL、API Key 与协议类型（`openai_chat` / `openai_responses` / `anthropic`）添加账号。
3. 模型需手动填写，或点击「从上游获取」后勾选添加。
4. 请求用量会回传缓存读取、缓存写入与 reasoning tokens。

主项目与开发文档见 [KanadrouteProject/Kanadroute](https://github.com/KanadrouteProject/Kanadroute)。

## 开源协议

本插件采用 **GNU Affero General Public License v3.0 (AGPL-3.0)** 开源，详见 [LICENSE](LICENSE)。
