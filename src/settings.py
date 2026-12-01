from dataclasses import dataclass

@dataclass
class Settings:
    mcp_url: str = "https://mcp.waterpointsmonitoring.net/mcp"
    transport: str = "http",  # "http" | "stdio"
    model: str = "ollama/llama3.1:8b"
    api_base: str = "http://localhost:11434"

    host: str = "localhost"
    port: int = 7860

    max_iterations: int = 4
    max_tokens: int = 1024
    temperature: float = 0.1
    num_ctx: int = 4096
    keep_alive: str = "30m"

    ollama_num_parallel: int = 1
    server_command: str = "uv"
    server_args: list[str] | None = None
    max_memory_turns: int = 4
    # request_timeout: float = 300.0,