"""
Decorator-based tool creation for Voice AI Framework.
Converts plain synchronous or asynchronous Python functions into BaseTool instances
with automatic JSON Schema generation from type hints and docstrings.
"""

from __future__ import annotations

import asyncio
import enum
import functools
import inspect
import re
import types
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    Literal,
    Optional,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from edgevoiceai.tools.base import BaseTool, ToolExecutionContext, ToolResult


def _parse_docstring_arg_descriptions(doc: str) -> dict[str, str]:
    """Extracts parameter descriptions from Google-style `Args:` docstring sections."""
    if not doc:
        return {}
    descriptions: dict[str, str] = {}
    lines = doc.splitlines()
    in_args = False
    current_param: str | None = None
    arg_pattern = re.compile(r"^\s{2,}([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\([^)]*\))?\s*:\s*(.+)$")

    for line in lines:
        stripped = line.strip()
        if re.match(r"^(Args|Arguments|Parameters)\s*:\s*$", stripped, re.IGNORECASE):
            in_args = True
            current_param = None
            continue
        if in_args and stripped and not line.startswith((" ", "\t")) and stripped.endswith(":"):
            break
        if not in_args:
            continue

        match = arg_pattern.match(line)
        if match:
            current_param = match.group(1)
            descriptions[current_param] = match.group(2).strip()
        elif current_param and stripped:
            descriptions[current_param] = f"{descriptions[current_param]} {stripped}".strip()
        elif not stripped:
            current_param = None

    return descriptions


def _unwrap_annotated(annotation: Any) -> tuple[Any, str | None]:
    """Unwraps `typing.Annotated[T, ...]` and extracts any string description metadata."""
    if get_origin(annotation) is Annotated:
        args = get_args(annotation)
        base_type = args[0]
        desc = next((a for a in args[1:] if isinstance(a, str)), None)
        return base_type, desc
    return annotation, None


def _python_type_to_schema(annotation: Any) -> dict[str, Any]:
    """Maps a Python type annotation to a Gemini-compatible JSON Schema dict."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {"type": "STRING"}

    annotation, annotated_desc = _unwrap_annotated(annotation)
    origin = get_origin(annotation)
    args = get_args(annotation)

    # Handle Optional[T] / T | None
    if origin is Union or origin is types.UnionType:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            schema = _python_type_to_schema(non_none[0])
            if annotated_desc and "description" not in schema:
                schema["description"] = annotated_desc
            return schema
        return {"type": "STRING"}

    if origin is Literal:
        literal_vals = list(args)
        schema: dict[str, Any] = {"type": "STRING", "enum": [str(v) for v in literal_vals]}
        if literal_vals and all(isinstance(v, int) and not isinstance(v, bool) for v in literal_vals):
            schema = {"type": "INTEGER", "enum": literal_vals}
        elif literal_vals and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in literal_vals):
            schema = {"type": "NUMBER", "enum": literal_vals}
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        schema = {"type": "STRING", "enum": [str(e.value) for e in annotation]}
        if annotated_desc:
            schema["description"] = annotated_desc
        return schema

    if annotation is str:
        schema = {"type": "STRING"}
    elif annotation is bool:
        schema = {"type": "BOOLEAN"}
    elif annotation is int:
        schema = {"type": "INTEGER"}
    elif annotation is float:
        schema = {"type": "NUMBER"}
    elif annotation is list or origin is list:
        item_schema = _python_type_to_schema(args[0]) if args else {"type": "STRING"}
        schema = {"type": "ARRAY", "items": item_schema}
    elif annotation is dict or origin is dict:
        schema = {"type": "OBJECT"}
    else:
        schema = {"type": "STRING"}

    if annotated_desc:
        schema["description"] = annotated_desc
    return schema


def _is_optional_annotation(annotation: Any) -> bool:
    """Returns True if an annotation allows None."""
    annotation, _ = _unwrap_annotated(annotation)
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        return type(None) in get_args(annotation)
    return False


def _is_context_param(param: inspect.Parameter, resolved_type: Any) -> bool:
    """Returns True if the function parameter expects ToolExecutionContext injection."""
    base_type, _ = _unwrap_annotated(resolved_type)
    if base_type is ToolExecutionContext:
        return True
    if param.name == "context" and resolved_type is inspect.Parameter.empty:
        return True
    return False


class FunctionTool(BaseTool):
    """
    BaseTool adapter wrapping a plain Python sync or async function.
    """

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        parameters_schema: Dict[str, Any] | None = None,
        prompt_instruction: str | None = None,
    ) -> None:
        self.func = func
        self._name = name or func.__name__
        doc = inspect.getdoc(func) or ""
        first_paragraph = doc.split("\n\n")[0].strip() if doc else ""
        # Strip Args section if no blank line separated it
        if first_paragraph and re.search(r"^(Args|Arguments|Parameters)\s*:", first_paragraph, re.MULTILINE):
            first_paragraph = re.split(r"\n(?:Args|Arguments|Parameters)\s*:", first_paragraph, maxsplit=1)[0].strip()
        self._description = description or first_paragraph or f"Executes the `{self._name}` tool."
        self._prompt_instruction = prompt_instruction
        self._is_async = inspect.iscoroutinefunction(func)

        self._context_param_name: str | None = None
        self._param_names: list[str] = []
        self._parameters_schema = (
            parameters_schema
            if parameters_schema is not None
            else self._build_schema_from_signature(func, doc)
        )
        functools.update_wrapper(self, func)

    def _build_schema_from_signature(self, func: Callable[..., Any], doc: str) -> Dict[str, Any]:
        sig = inspect.signature(func)
        try:
            hints = get_type_hints(func, include_extras=True)
        except Exception:
            hints = {}

        doc_descs = _parse_docstring_arg_descriptions(doc)
        properties: Dict[str, Any] = {}
        required: list[str] = []

        for param_name, param in sig.parameters.items():
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue

            resolved = hints.get(param_name, param.annotation)
            if _is_context_param(param, resolved):
                self._context_param_name = param_name
                continue

            self._param_names.append(param_name)
            prop_schema = _python_type_to_schema(resolved)
            if "description" not in prop_schema and param_name in doc_descs:
                prop_schema["description"] = doc_descs[param_name]
            properties[param_name] = prop_schema

            if param.default is inspect.Parameter.empty and not _is_optional_annotation(resolved):
                required.append(param_name)

        schema: Dict[str, Any] = {
            "type": "OBJECT",
            "properties": properties,
        }
        if required:
            schema["required"] = required
        return schema

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def parameters_schema(self) -> Dict[str, Any]:
        return self._parameters_schema

    @property
    def prompt_instruction(self) -> Optional[str]:
        return self._prompt_instruction

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Allows calling the decorated function directly in normal Python code and tests."""
        return self.func(*args, **kwargs)

    async def execute(self, args: Dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        sig = inspect.signature(self.func)
        call_kwargs: Dict[str, Any] = {}

        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_var_kw:
            call_kwargs.update(args)
        else:
            for param_name, param in sig.parameters.items():
                if param_name == self._context_param_name:
                    continue
                if param_name in args:
                    call_kwargs[param_name] = args[param_name]

        if self._context_param_name:
            call_kwargs[self._context_param_name] = context

        if self._is_async:
            raw_result = await self.func(**call_kwargs)
        else:
            raw_result = await asyncio.to_thread(self.func, **call_kwargs)

        if isinstance(raw_result, ToolResult):
            return raw_result
        if isinstance(raw_result, dict):
            return ToolResult(status="success", data=raw_result)
        if raw_result is None:
            return ToolResult(status="success", message="Done.")
        return ToolResult(status="success", message=str(raw_result))


@overload
def tool(func: Callable[..., Any]) -> FunctionTool: ...


@overload
def tool(
    func: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    parameters_schema: Dict[str, Any] | None = None,
    prompt_instruction: str | None = None,
) -> Callable[[Callable[..., Any]], FunctionTool]: ...


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    parameters_schema: Dict[str, Any] | None = None,
    prompt_instruction: str | None = None,
) -> FunctionTool | Callable[[Callable[..., Any]], FunctionTool]:
    """
    Decorator that converts any sync or async Python function into a BaseTool.

    Can be used with or without arguments:

        @tool
        def get_weather(city: str) -> str:
            \"\"\"Gets current weather for a city.\"\"\"
            return f"Sunny in {city}"

        @tool(prompt_instruction="Always confirm date and time first.")
        async def book_appointment(name: str, date: str) -> str:
            \"\"\"Books an appointment.\"\"\"
            return f"Booked for {name} on {date}"
    """
    def _wrap(fn: Callable[..., Any]) -> FunctionTool:
        if isinstance(fn, FunctionTool):
            return fn
        return FunctionTool(
            fn,
            name=name,
            description=description,
            parameters_schema=parameters_schema,
            prompt_instruction=prompt_instruction,
        )

    if func is not None:
        return _wrap(func)
    return _wrap
