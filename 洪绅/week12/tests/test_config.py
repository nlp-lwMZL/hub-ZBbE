import pytest

from agent.config import Settings


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch, tmp_path):
    """切换到临时目录并移除配置环境变量，使测试不受本机密钥和配置文件影响。"""
    monkeypatch.chdir(tmp_path)
    for name in (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "AGENT_MODEL",
        "DEEPSEEK_API_KEY",
        "MAX_ROUNDS",
        "ENABLE_BASH",
    ):
        monkeypatch.delenv(name, raising=False)


def test_generic_config(monkeypatch):
    """验证通用模型配置优先于旧密钥，并检查默认轮数和终端权限。"""
    monkeypatch.setenv("OPENAI_API_KEY", "old")
    monkeypatch.setenv("LLM_API_KEY", "local")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("LLM_MODEL", "custom")
    assert Settings.load() == Settings(
        "local", "http://localhost:1234/v1", "custom", 8, False
    )


def test_legacy_config(monkeypatch):
    """验证未提供通用配置时仍可使用旧密钥及默认服务地址和模型。"""
    monkeypatch.setenv("OPENAI_API_KEY", "old")
    assert Settings.load() == Settings(
        "old", "https://api.openai.com/v1", "gpt-4o-mini", 8, False
    )


def test_no_cross_provider_fallback(monkeypatch):
    """验证通用配置不完整时明确报错，避免混用其他服务的凭据。"""
    monkeypatch.setenv("OPENAI_API_KEY", "old")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        Settings.load()
    monkeypatch.setenv("LLM_API_KEY", "new")
    with pytest.raises(ValueError, match="LLM_MODEL"):
        Settings.load()


def test_search_key_isolation(monkeypatch):
    """检查搜索密钥优先级、官方地址匹配规则以及配置打印时的密钥隐藏。"""
    monkeypatch.setenv("LLM_API_KEY", "model-secret")
    monkeypatch.setenv("LLM_MODEL", "demo")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.deepseek.com.example.org")
    assert not Settings.load().deepseek_api_key
    monkeypatch.setenv("LLM_BASE_URL", "https://api.deepseek.com/v1/")
    assert Settings.load().deepseek_api_key == "model-secret"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "search-secret")
    assert Settings.load().deepseek_api_key == "search-secret"
    assert "secret" not in repr(Settings.load())
