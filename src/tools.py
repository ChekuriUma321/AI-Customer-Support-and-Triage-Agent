"""MCP-style typed tool registry with Pydantic input/output contracts."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Type

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.db import get_order_by_id, update_order_status
from src.rag import search_policies


# --- 1. Pydantic Input & Output Contracts ---


class GetOrderInput(BaseModel):
    """Strict input contract for looking up a single order."""

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d+$",
        description="Order identifier in format ORD-101.",
    )

    @field_validator("order_id", mode="before")
    @classmethod
    def normalize_order_id(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class UpdateOrderStatusInput(BaseModel):
    """Strict input contract for updating an order status after approval."""

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d+$",
        description="Order identifier in format ORD-101.",
    )
    new_status: Literal[
        "processing",
        "shipped",
        "delivered",
        "refund_approved",
        "refund_rejected",
        "cancelled",
    ] = Field(..., description="Approved target order status.")

    @field_validator("order_id", mode="before")
    @classmethod
    def normalize_order_id(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class SearchPoliciesInput(BaseModel):
    """Strict input contract for semantic RAG search across policy docs."""

    query: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="Customer question or keywords to match against company policies.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Number of top policy chunks to return (1 to 5).",
    )

    @field_validator("query", mode="before")
    @classmethod
    def strip_query(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value


class ToolResult(BaseModel):
    """Standardized JSON response returned by every tool call."""

    ok: bool
    tool_name: str
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


# --- 2. MCP-Style Tool Registry ---


@dataclass
class ToolSpec:
    """Metadata + validator + Python function for one registered tool."""

    name: str
    description: str
    input_schema: Type[BaseModel]
    handler: Callable[[BaseModel], Optional[Dict[str, Any]]]


class ToolRegistry:
    """Central registry exposing JSON schemas (list_tools) and safe execution."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        description: str,
        input_schema: Type[BaseModel],
        handler: Callable[[BaseModel], Optional[Dict[str, Any]]],
    ) -> None:
        self._tools[name] = ToolSpec(
            name=name,
            description=description,
            input_schema=input_schema,
            handler=handler,
        )

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return MCP-style tool definitions with JSON Schema input contracts."""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "inputSchema": spec.input_schema.model_json_schema(),
            }
            for spec in self._tools.values()
        ]

    def execute(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Validate inputs with Pydantic, invoke the tool, and return JSON."""
        if name not in self._tools:
            return ToolResult(
                ok=False,
                tool_name=name,
                error=f"Unknown tool: '{name}'",
            ).model_dump()

        spec = self._tools[name]
        try:
            validated_args = spec.input_schema.model_validate(arguments)
        except ValidationError as exc:
            first_error = exc.errors()[0]["msg"]
            return ToolResult(
                ok=False,
                tool_name=name,
                error=f"Invalid tool arguments: {first_error}",
            ).model_dump()

        try:
            payload = spec.handler(validated_args)
            if payload is None:
                return ToolResult(
                    ok=False,
                    tool_name=name,
                    error="Record not found.",
                ).model_dump()
            return ToolResult(
                ok=True,
                tool_name=name,
                data=payload,
            ).model_dump()
        except Exception as exc:
            return ToolResult(
                ok=False,
                tool_name=name,
                error=f"Tool execution error: {exc}",
            ).model_dump()


# --- 3. Tool Handlers & Default Registry Instance ---


def _handle_get_order(args: GetOrderInput) -> Optional[Dict[str, Any]]:
    return get_order_by_id(args.order_id)


def _handle_update_order_status(
    args: UpdateOrderStatusInput,
) -> Optional[Dict[str, Any]]:
    return update_order_status(args.order_id, args.new_status)


def _handle_search_policies(args: SearchPoliciesInput) -> Dict[str, Any]:
    matches = search_policies(query=args.query, top_k=args.top_k)
    return {"matches": matches, "count": len(matches)}


def build_default_registry() -> ToolRegistry:
    """Create the shared registry with SQLite order tools and RAG policy search."""
    registry = ToolRegistry()
    registry.register(
        name="get_order",
        description="Look up a customer order record from SQLite by order_id.",
        input_schema=GetOrderInput,
        handler=_handle_get_order,
    )
    registry.register(
        name="update_order_status",
        description="Update an order status in SQLite after approval or workflow action.",
        input_schema=UpdateOrderStatusInput,
        handler=_handle_update_order_status,
    )
    registry.register(
        name="search_policies",
        description="Search company refund, shipping, and escalation policies using local RAG.",
        input_schema=SearchPoliciesInput,
        handler=_handle_search_policies,
    )
    return registry


tool_registry = build_default_registry()