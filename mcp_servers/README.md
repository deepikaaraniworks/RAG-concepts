Model Context Protocol (MCP) Servers
------------------------------------
This folder contains local Model Context Protocol (MCP) server implementations built with Python. These servers connect directly to Claude Desktop (or any compatible MCP client) to extend the model's capabilities with custom, locally executed Python tools.

Overview
--------
The Model Context Protocol (MCP) provides a standardized way for Large Language Models to securely discover and interact with external tools, local functions, and structured workflows.
Instead of relying solely on text generation, Claude Desktop launches these local Python servers in the background over standard input/output (stdio), allowing the model to understand available tool schemas, request user permission, and execute multi-step tasks through natural language prompts.

Architecture
------------
text
Natural Language Prompt
         │
         ▼
   MCP Client (Claude Desktop)
         │  (JSON-RPC over stdio)
         ▼
   Local Python MCP Server
         └── Discovers & executes registered tools
Use code with caution.

Prerequisites
-------------
• Python 3.10+ installed locally
• Claude Desktop (or another MCP-compatible client)
• MCP Python SDK


General Setup & Usage
---------------------
1. Install the MCP SDK
______________________
Install the official Model Context Protocol Python package in your local Python environment:
bash
pip install "mcp[cli]"
Use code with caution.

2. Register a Server in Claude Desktop
______________________________________
1. Open Claude Desktop and navigate to Settings → Developer (or Extensions) → Edit Config to open the JSON configuration file.
2. Register your server under the mcpServers section by specifying the full path to your local Python executable and the full path to the target server script.
3. Save the configuration file and completely restart Claude Desktop so the client discovers and initializes the server.

3. Interact via Prompts
_______________________
Once the server status shows as Running, start a new conversation in Claude Desktop and issue natural language requests. Claude will automatically select the appropriate tools, ask for execution approval, and return the final response.

Tech Stack
----------
• Language: Python
• Protocol: Model Context Protocol (MCP)
• Transport: stdio
• Client: Claude Desktop
