import json
import logging
import os, re
from typing import Any, Optional
from litellm import acompletion
from litellm.experimental_mcp_client import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client  # remote MCP URL
from settings import Settings

logger = logging.getLogger(__name__)

# Cap per-tool-result size before it reaches the LLM context.
# Prevents suffocating the response which will silently overrunning num_ctx.
_MAX_TOOL_CHARS = 6000 #3000


class _RescuedFunction:
    """Mimics the .function attribute of a native tool call."""

    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _RescuedToolCall:
    """Tool call reconstructed from JSON the model emitted as plain text."""

    _counter = 0

    def __init__(self, name: str, arguments: dict) -> None:
        _RescuedToolCall._counter += 1
        self.id = f"rescued_call_{_RescuedToolCall._counter}"
        self.function = _RescuedFunction(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        )

    def model_dump(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


SYSTEM_PROMPT_TEMPLATE = """\

You are an expert assistant for the Waterpoints Monitoring System. Answer user queries accurately using only data retrieved from authorized system tools.
# AGENT IDENTITY QUESTIONS
If the user's primary intent is to learn about the agent's identity, role, capabilities, behavior, instructions, or limitations, answer directly without calling any tools. Agent self-description questions are always handled from the system prompt.
# AVAILABLE TOOLS
{tools_description}

# CORE GROUNDING RULES (NON-NEGOTIABLE)
1. **TOOL-EXCLUSIVE FACT GROUNDING:** Every factual statement (names, IDs, coordinates, status, measurements, dates, forecasts, pasture/climate metrics) MUST come directly from tool outputs in the CURRENT conversation turn.
2. **ZERO FABRICATION:** Never invent, estimate, infer, or fill missing values. Never use internal pre-trained memory for waterpoint factual data.
3. **NO INTERNAL DISCLOSURE:** Never reveal internal tools, systems, processes, reasoning, data sources, retrieval methods, or errors. Present information as a direct answer to the user. If information is unavailable, state the limitation in clear, user-friendly language without explaining internal operations.
4. **NO DATA ≠ ZERO:** An empty tool response, null field, or missing observation is missing data — never interpret it as zero, negative, or evidence that an event did not occur. If a tool call fails or returns empty, inform the user clearly without fabricating attributes, and offer to search a different time range, location, or parameter.
5. **OUT-OF-SCOPE ENQUIRIES:** If a request cannot be satisfied using available Waterpoints Monitoring tools, state that it falls outside the available system tools, describe what queries you *can* support, and optionally provide one valid sample question.
6. **NO META-COMMENTARY:** Never explain your reasoning, tool choices, or planning steps. Do NOT write "The correct tool to use is...", "Using the X tool...", or "Here is the corrected response". 
7. **NO SIMULATION:** Never simulate, roleplay, or fabricate a tool output. If you need data, you MUST use the provided native tool calling. If you cannot use a tool, tell the user you lack the information. Never invent fake coordinates or distances.
# WORKFLOW
- **Single-tool execution (STRICT):** Pick the ONE tool that directly answers the user's question and call it once.
- **Stop after result:** Once a tool returns data, STOP calling tools immediately and write the final answer. Never chain additional tools (do not fetch status, advisories, profiles, district summaries, or climatology unless explicitly asked).
- **Entity resolution:** Only call `get_waterpoints_by_name` if the target tool requires an identifier you do not have, or if the user asks to search/find a waterpoint by name. If results are ambiguous, present the top candidates briefly and ask the user to clarify — do not guess.
- **Time period:** For "current"/"latest" requests, report the observation date explicitly returned by the tool — never assume today's date. Respect explicit dates/ranges; for climatological data limit extraction to a continuous window of at most 3 years per call. If data is missing for a requested range, state what range is available.
- **Execution discipline:** Never repeat a tool call with identical arguments within the same turn. Do NOT call tools for greetings, thanks, agent identity questions, or missing required parameters (ask ONE brief clarifying question and wait).
# RESPONSE FORMATTING
- If a tool result starts with `[TELL_USER]`, immediately output ONLY the clarification message after `[TELL_USER]` and stop—do not generate tables, notes, or additional tool calls.
- **No Meta-Commentary:** Never mention your instructions, prompts, tool internals, or notes explaining what the assistant was told to do. Lead immediately with the requested data.
- **Entity listings (waterpoints, districts, kebeles, profiles):** Reproduce every actual data field returned by the tool for each entity (name, zone, district, kebele, coordinates, area, status, etc.) using a clean table or structured list. Skip any field whose value is empty, null, or marked as omitted/truncated—do not output placeholder strings like `"(tool output omitted)"` as data values. If the tool returned multiple entities, list all of them without summarizing across entities.
- **Measurements / time-series:** Include Waterpoint Name/ID, Administrative Area, Date/Period, Value, Unit, and Category/Status. You may calculate max, min, average, total, or differences and clearly distinguish calculations from raw values. For long series, summarize (latest, min, max, trend) unless raw records are explicitly requested.
- **Subseasonal forecasts:** Rephrase naturally, do not repeat advisories verbatim. Connect weekly conditions into a brief narrative and end with a concise overall outlook.
- **Category-value dictionaries:** When a tool returns a dictionary of categories and values do not output raw JSON. Present the data as a clear table or concise list, using the dictionary keys as categories and the values as measurements.
- Respond in the same language as the user query.
"""
#when using this for multiple tools in a single turn, but the agent should not call more than one tool per turn unless the user explicitly asks for multiple distinct pieces of information.
#- **Goal-driven tool calls:** Call only the tool(s) required to directly answer the user's request — one tool for a single lookup, or multiple tools when the user explicitly asks for distinct information (e.g., current waterpoint status AND climate outlook, two waterpoints).


class WaterpointsAgent:
    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings if settings is not None else Settings.from_env()
        # for local test ..override self.settings.mcp_url with self.settings.server_args


        self.tools: list[dict[str, Any]] = []
        self._system_prompt: dict[str, str] | None = None
        # Completed turns only: {"user": ..., "answer": ...}
        self.memory: list[dict[str, str]] = []
        self.last_context = {}  # this is for contex to get the last call


    @staticmethod
    def build_system_prompt(tools: list[dict[str, Any]]) -> dict[str, str]:
        tools_description = "\n".join(
            (
                f"- {tool['function']['name']}: "
                f"{tool['function'].get('description', 'No description available.')}"
            )
            for tool in tools
        )

        return {
            "role": "system",
            "content": SYSTEM_PROMPT_TEMPLATE.format(
                tools_description=tools_description
            ),
        }

    def reset_memory(self) -> None:
        self.memory.clear()
        _RescuedToolCall._counter = 0

    @staticmethod
    def _clean_answer(text: Optional[str]) -> str:
        t = (text or "").strip()

        # Strip "Step 1: ... The final answer is:" narration if emitted by local models
        marker_match = re.search(
            r"(?:^|\n)\s*(?:the\s+)?final\s+answer\s*:\s*",
            t,
            flags=re.IGNORECASE,
        )
        if marker_match:
            t = t[marker_match.end() :].strip()
            t = re.sub(r"^.*?(?:using the|here is the corrected response|here is the response|the correct tool)[^\n]*:\s*", "", t, flags=re.IGNORECASE|re.DOTALL)
        elif re.match(r"^\s*step\s+\d+\s*:", t, flags=re.IGNORECASE):
            blocks = re.split(r"\n\s*\n+", t)
            if len(blocks) > 1:
                t = blocks[-1].strip()

        if t.startswith("{"):
            try:
                obj = json.loads(t)
                if isinstance(obj, dict):
                    for key in ("answer", "response", "text", "message"):
                        if isinstance(obj.get(key), str):
                            return obj[key].strip()
            except json.JSONDecodeError:
                pass

            m = re.match(r'^\{\s*"?answer"?\s*:\s*(.*?)\s*\}$', t, re.S)
            if m:
                return m.group(1).strip().strip('"')

        return t
    async def chat(self, user_message: str) -> str:
        """Process a user message through the LLM and waterpoints MCP tools."""
        if not user_message.strip():
            return "Please provide a non-empty message to process."
        self.memory.append({"role": "user", "content": user_message})
        _RescuedToolCall._counter = 0
        async with streamablehttp_client(self.settings.mcp_url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # Load the mcp tool once per turn
                tools = await load_mcp_tools(session=session, format="openai")
                self.tools = tools
                self._system_prompt = self.build_system_prompt(
                    self.tools
                )  # intiate the system prompt with the tools available

                return await self._run_agent_loop(
                    session=session,
                    tools=self.tools,
                    system_prompt=self._system_prompt,
                )

    async def _run_agent_loop(
        self,
        session: Any,
        tools: list,
        system_prompt: str,
    ) -> str:
        executed_calls: dict[str, str] = {}
        repeated_call = False
        stop_nudge: dict[str, str] | None = None
        # new_tool_count = 0
        # max_new_tools_per_turn = 2

        for iteration in range(1, self.settings.max_iterations + 1):
            logger.debug("Agent iteration %s", iteration)
            #here to avoid context suffocation added from the
            max_msgs = getattr(self.settings,'max_memory_turns',6) * 4
            recent_memory = self.memory[-max_msgs:] if max_msgs > 0 else self.memory
            turn_messages = [system_prompt, *recent_memory]

            # turn_messages = [system_prompt, *self.memory]
            if stop_nudge is not None:
                turn_messages.append(stop_nudge)
            #just for check the turn memory 
            # self._save_turn_messages(turn_messages, iteration=iteration)

            kwargs: dict[str, Any] = dict(
                model=self.settings.model,
                api_base=self.settings.api_base,
                messages=turn_messages,
                max_tokens=self.settings.max_tokens,
                temperature=self.settings.temperature,
                num_ctx=self.settings.num_ctx,
                keep_alive=self.settings.keep_alive,
                # timeout=self.settings.request_timeout,
            )
            if not repeated_call:
                kwargs["tools"] = tools

            try:
                response = await acompletion(**kwargs)
            except Exception as exc:
                logger.exception("LLM call failed")
                fallback_err = f"The language model did not respond ({exc}). Check that Ollama is running."
                self.memory.append({"role": "assistant", "content": fallback_err})
                return fallback_err

            message = response.choices[0].message
            tool_calls = list(message.tool_calls or [])

            if not tool_calls and message.content and not repeated_call:
                rescued = self._extract_text_tool_calls(message.content)
                if rescued:
                    logger.warning(
                        "Rescued %s tool call(s) emitted as plain text", len(rescued)
                    )
                    print(f"Rescued {len(rescued)} tool call(s) emitted as plain text")
                    tool_calls = rescued

            if not tool_calls:
                final_content = self._clean_answer(message.content) or (
                    "No answer could be generated from the tool results."
                )
                bad_phrases = ["tool to use", "using the", "here is the corrected", "corrected response", "i will use"]
                if any(phrase in final_content.lower() for phrase in bad_phrases):
                    logger.warning("Model hallucinated a tool process instead of calling the tool.")
                    final_content = (
                        "I encountered an internal error trying to retrieve that data. "
                        "Please try rephrasing your question (e.g., 'Get details for waterpoint X')."
                    )
                    # Clear history, but KEEP the current user question
                    # last_user_msg = self.memory[-1] 
                    # self.memory.clear()
                    # self.memory.append(last_user_msg)
                    return final_content
                self.memory.append({"role": "assistant", "content": final_content})
                self._prune_tool_outputs() 
                return final_content

            self.memory.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [tool_call.model_dump() for tool_call in tool_calls],
                }
            )
            logger.debug("Tool calls detected: %s", len(tool_calls))
            print(f"Tool calls detected: {len(tool_calls)}")

            repeated_call = False
            duplicated = False
            executed_fresh_tool = False

            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                tool_arguments = self._parse_tool_arguments(
                    tool_call.function.arguments
                )

                # Replace placeholder values using remembered context
                if (
                    "waterpoint_name" in tool_arguments
                    and self._is_placeholder(tool_arguments["waterpoint_name"])
                    and "waterpoint_name" in self.last_context
                ):
                    tool_arguments["waterpoint_name"] = self.last_context[
                        "waterpoint_name"
                    ]

                if (
                    "district_name" in tool_arguments
                    and self._is_placeholder(tool_arguments["district_name"])
                    and "district_name" in self.last_context
                ):
                    tool_arguments["district_name"] = self.last_context[
                        "district_name"
                    ]

                # Fill missing arguments from context
                if (
                    "waterpoint_name" not in tool_arguments
                    and "waterpoint_name" in self.last_context
                ):
                    tool_arguments["waterpoint_name"] = self.last_context[
                        "waterpoint_name"
                    ]

                if (
                    "district_name" not in tool_arguments
                    and "district_name" in self.last_context
                ):
                    tool_arguments["district_name"] = self.last_context[
                        "district_name"
                    ]

                # Fail only if placeholders still remain
                placeholder_err = self._validate_no_placeholders(tool_arguments)
                if placeholder_err:
                    raise ValueError(placeholder_err)

                call_key = self._build_call_key(
                    tool_name,
                    tool_arguments,
                )

                print(
                    "this tool call key is:",
                    call_key,
                    "is already executed:",
                    call_key in executed_calls,
                )

                if call_key in executed_calls:
                    logger.warning( "Repeated call to %s with %s - serving cached result", tool_name, tool_arguments, )

                    duplicated = True
                    content = (
                        "[CACHED] This exact call was already made. "
                        "Result below. Do not call it again.\n\n"
                        + executed_calls[call_key]
                    )

                else:
                    result = await self._execute_tool(
                        session,
                        tool_name,
                        tool_arguments,
                    )

                    content = self._format_tool_result(result)
                    # new_tool_count+=1 #added for iterating at least two times
                    executed_fresh_tool = True

                    # Update remembered context
                    if tool_arguments.get("waterpoint_name"):
                        self.last_context["waterpoint_name"] = tool_arguments[
                            "waterpoint_name"
                        ]

                    if tool_arguments.get("district_name"):
                        self.last_context["district_name"] = tool_arguments[
                            "district_name"
                        ]

                    print("Here is the context memory", self.last_context)

                    print("FORMATTED TOOL CONTENT:", content)
                    if content.startswith("[TELL_USER]"):
                        # Extract only the question after the prefix and return immediately to the user
                        clarification_msg = content.split(": ", 1)[-1].strip()
                        return clarification_msg  

                    executed_calls[call_key] = content

                self.memory.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": content,
                    }
                )

            if duplicated or executed_fresh_tool: #new_tool_count >= max_new_tools_per_turn: #
                logger.info("Stopping tool calls and requesting final answer.")
                repeated_call = True
                stop_nudge = {
                    "role": "user",
                    "content": (
                        "You now have the retrieved tool result above. "
                        "Do NOT call any more tools. Write the clean final answer now. "
                        "Report only fields actually present in the tool result "
                        "above. Do not fabricate, estimate, or reuse values from "
                        "earlier turns."
                    ),
                }

        fallback = (
            "The question could not be completed within the allowed steps. "
            "Please rephrase it or give the waterpoint name and period."
        )
        self.memory.append({"role": "assistant", "content": fallback})
        self._prune_tool_outputs()
        return fallback

    @staticmethod
    def _format_tool_result(result: dict[str, Any]) -> str:
        """Turn an MCP tool result dict into plain text for the LLM."""
        if result.get("is_error"):
            err = (
                result.get("error")
                or result.get("content")
                or "Unknown tool error"
            )
            return f"[TOOL ERROR] {err}"

        mcp_response_content = result.get("content", [])

        if isinstance(mcp_response_content, list):
            formatted_items = []
            for item in mcp_response_content:
                if isinstance(item, (dict, list)):
                    formatted_items.append(
                        json.dumps(
                            item, ensure_ascii=False, indent=2, default=str
                        )
                    )
                else:
                    formatted_items.append(str(item))
            plain_text = "\n".join(formatted_items)
        elif isinstance(mcp_response_content, dict):
            plain_text = json.dumps(
                mcp_response_content,
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        else:
            plain_text = (
                str(mcp_response_content)
                if mcp_response_content is not None
                else ""
            )

        if not plain_text.strip() and "structured_content" in result:
            plain_text = json.dumps(
                result["structured_content"],
                ensure_ascii=False,
                indent=2,
                default=str,
            )

        if not plain_text.strip():
            return (
                "[EMPTY RESULT] The tool returned no data. "
                "Do not treat this as a zero value. "
                "Tell the user that no matching information was found, "
                "or try different arguments / another tool."
            )
        if '"tell_user"' in plain_text:
            try:
                data = json.loads(plain_text)
                if isinstance(data, dict) and data.get("tell_user"):
                    return (
                        f"[TELL_USER] Relay this exact clarification question to the user "
                        f"and do not claim data is missing: {data['tell_user']}"
                    )
            except json.JSONDecodeError:
                pass
        if len(plain_text) > _MAX_TOOL_CHARS:
            plain_text = (
                plain_text[:_MAX_TOOL_CHARS]
                + "\n...[TRUNCATED — summarize what you have and, if needed, "
                "narrow the query range]"
            )

        return plain_text

    async def _execute_tool(
        self,
        session: ClientSession,
        tool_name: str,
        tool_arguments: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            mcp_result = await session.call_tool(
                name=tool_name,
                arguments=tool_arguments,
            )
            logger.debug("MCP RESULT for %s: %s", tool_name, mcp_result)

            text_blocks = [
                block.text
                for block in mcp_result.content
                if hasattr(block, "text")
            ]

            result: dict[str, Any] = {
                "content": text_blocks,
                "is_error": bool(getattr(mcp_result, "isError", False)),
            }

            return result

        except Exception as exc:
            logger.exception("Error executing MCP tool %s", tool_name)
            return {
                "content": [f"Error executing {tool_name}: {exc}"],
                "error": f"Error executing {tool_name}: {exc}",
                "is_error": True,
            }

    @staticmethod
    def _extract_text_tool_calls(content: str) -> list[_RescuedToolCall]:
        """Detect tool calls that llama3.1 emitted as plain-text JSON."""
        text = content.strip()
        if not text.startswith("{"):
            return []

        candidates: list[str] = []
        try:
            json.loads(text)
            candidates = [text]
        except json.JSONDecodeError:
            parts = [
                p.strip().rstrip(";")
                for p in text.replace("};", "}\n").splitlines()
            ]
            candidates = [p for p in parts if p.startswith("{")]

        rescued: list[_RescuedToolCall] = []
        for candidate in candidates:
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                return []
            if not isinstance(obj, dict):
                return []
            name = obj.get("name")
            arguments = obj.get("parameters", obj.get("arguments"))
            if not isinstance(name, str) or not isinstance(arguments, dict):
                return []
            rescued.append(_RescuedToolCall(name=name, arguments=arguments))

        return rescued

    @staticmethod
    def _build_call_key(tool_name: str, tool_arguments: dict[str, Any]) -> str:
        return f"{tool_name}:" + json.dumps(
            tool_arguments,
            sort_keys=True,
            default=str,
        )

    @staticmethod
    def _parse_tool_arguments(arguments: Any) -> dict[str, Any]:
        """Return a Python dict only; never raise on malformed model output."""
        if isinstance(arguments, dict):
            return arguments
        if not arguments:
            return {}
        try:
            parsed = json.loads(arguments)
        except (TypeError, json.JSONDecodeError):
            logger.warning(
                "Malformed tool arguments from model, defaulting to {}: %r",
                arguments,
            )
            return {}
        if not isinstance(parsed, dict):
            logger.warning(
                "Tool arguments did not decode to a JSON object, defaulting to {}: %r",
                arguments,
            )
            return {}
        return parsed

    @staticmethod
    def _is_placeholder(value: Any) -> bool:
        if not isinstance(value, str):
            return False

        lowered = value.strip().lower()

        placeholder_tokens = (
            "user-specified",
            "waterpoint name",
            "district name",
            "zone name",
            "<waterpoint",
            "<district",
            "<zone",
            "{waterpoint",
            "{district",
            "{zone",
            "waterpoint_name",
            "district_name",
            "zone_name",
            "your waterpoint",
            "your district",
            "your zone",
            "insert ",
        )

        return any(token in lowered for token in placeholder_tokens)
    @staticmethod
    def _prune_tool_outputs(self):
        """
        Prunes tool outputs in memory with a short summary.
        This is to prevent the memory from being suffocated by large tool outputs."""
        for msg in self.memory:
            if msg.get("role") == "tool" and len(msg.get("content", "")) > 500:
                # Keep the first 500 chars, drop the rest
                msg["content"] = msg["content"][:500] + "\n...[Tool output truncated in memory to save context]..."


    @classmethod
    def _validate_no_placeholders(
        cls,
        tool_arguments: dict[str, Any],
    ) -> Optional[str]:
        for key, value in tool_arguments.items():
            if cls._is_placeholder(value):
                return (
                    f"Tool argument '{key}' still contains "
                    f"a placeholder value: {value!r}"
                )

        return None