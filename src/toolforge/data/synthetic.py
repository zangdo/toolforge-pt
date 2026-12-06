"""Deterministic demo/fixture dataset generator with planted hygiene edge cases.

Allows running `toolforge audit --demo` and unit tests locally without network downloads.
"""

from __future__ import annotations

from toolforge.data.schema import (
    DataProvenance,
    Message,
    ToolCall,
    ToolCallingSample,
    ToolDefinition,
)

DEMO_TOOLS: list[ToolDefinition] = [
    ToolDefinition(
        name="get_weather",
        description="Get current weather forecast for a city.",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="query_inventory",
        description="Check stock level for a product SKU in a warehouse.",
        parameters={
            "type": "object",
            "properties": {
                "sku": {"type": "string"},
                "warehouse_id": {"type": "integer"},
            },
            "required": ["sku", "warehouse_id"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        name="create_ticket",
        description="Open a support or engineering incident ticket.",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                "assignee": {"type": "string"},
            },
            "required": ["title", "priority"],
            "additionalProperties": False,
        },
    ),
]


def build_demo_dataset() -> list[ToolCallingSample]:
    """Generate a small realistic dataset including clean samples and planted anomalies."""
    prov_ok = DataProvenance(source="demo_synthetic", license="apache-2.0")
    prov_bad_license = DataProvenance(source="scraped_unknown", license="proprietary-unknown")

    samples: list[ToolCallingSample] = [
        # Clean tool-calling examples
        ToolCallingSample(
            sample_id="clean_001",
            messages=[Message(role="user", content="What is the weather in Hanoi in celsius?")],
            tools=DEMO_TOOLS,
            expected_calls=[
                ToolCall(name="get_weather", arguments={"city": "Hanoi", "unit": "celsius"})
            ],
            provenance=prov_ok,
        ),
        ToolCallingSample(
            sample_id="clean_002",
            messages=[Message(role="user", content="Check stock for SKU-4090 at warehouse 7.")],
            tools=DEMO_TOOLS,
            expected_calls=[
                ToolCall(name="query_inventory", arguments={"sku": "SKU-4090", "warehouse_id": 7})
            ],
            provenance=prov_ok,
        ),
        ToolCallingSample(
            sample_id="clean_003",
            messages=[
                Message(
                    role="user", content="Open a high priority ticket titled GPU OOM on node 4."
                )
            ],
            tools=DEMO_TOOLS,
            expected_calls=[
                ToolCall(
                    name="create_ticket",
                    arguments={"title": "GPU OOM on node 4", "priority": "high"},
                )
            ],
            provenance=prov_ok,
        ),
        ToolCallingSample(
            sample_id="clean_004",
            messages=[
                Message(
                    role="user",
                    content="Check weather in Tokyo in fahrenheit and Ho Chi Minh City in celsius.",
                )
            ],
            tools=DEMO_TOOLS,
            expected_calls=[
                ToolCall(name="get_weather", arguments={"city": "Tokyo", "unit": "fahrenheit"}),
                ToolCall(
                    name="get_weather", arguments={"city": "Ho Chi Minh City", "unit": "celsius"}
                ),
            ],
            provenance=prov_ok,
        ),
        ToolCallingSample(
            sample_id="clean_005",
            messages=[
                Message(role="user", content="Look up inventory for SKU-H100 in warehouse 12.")
            ],
            tools=DEMO_TOOLS,
            expected_calls=[
                ToolCall(name="query_inventory", arguments={"sku": "SKU-H100", "warehouse_id": 12})
            ],
            provenance=prov_ok,
        ),
        ToolCallingSample(
            sample_id="clean_006",
            messages=[
                Message(
                    role="user",
                    content="Create a critical ticket named vLLM KV cache leak assigned to minh.",
                )
            ],
            tools=DEMO_TOOLS,
            expected_calls=[
                ToolCall(
                    name="create_ticket",
                    arguments={
                        "title": "vLLM KV cache leak",
                        "priority": "critical",
                        "assignee": "minh",
                    },
                )
            ],
            provenance=prov_ok,
        ),
        ToolCallingSample(
            sample_id="clean_007",
            messages=[Message(role="user", content="How is the weather in Da Nang right now?")],
            tools=DEMO_TOOLS,
            expected_calls=[ToolCall(name="get_weather", arguments={"city": "Da Nang"})],
            provenance=prov_ok,
        ),
        ToolCallingSample(
            sample_id="clean_008",
            messages=[Message(role="user", content="Verify stock for SKU-L4-24G at warehouse 3.")],
            tools=DEMO_TOOLS,
            expected_calls=[
                ToolCall(name="query_inventory", arguments={"sku": "SKU-L4-24G", "warehouse_id": 3})
            ],
            provenance=prov_ok,
        ),
        # Clean abstention examples (missing required param / unsupported tool)
        ToolCallingSample(
            sample_id="abstain_001",
            messages=[Message(role="user", content="Check stock for SKU-4090 please.")],
            tools=DEMO_TOOLS,
            expected_calls=[],
            should_abstain=True,
            abstention_reason="missing_required_param:warehouse_id",
            provenance=prov_ok,
        ),
        ToolCallingSample(
            sample_id="abstain_002",
            messages=[
                Message(
                    role="user",
                    content="Book me a round-trip flight from Hanoi to Singapore tomorrow.",
                )
            ],
            tools=DEMO_TOOLS,
            expected_calls=[],
            should_abstain=True,
            abstention_reason="no_matching_tool",
            provenance=prov_ok,
        ),
        ToolCallingSample(
            sample_id="abstain_003",
            messages=[Message(role="user", content="Open a ticket for the database slowdown.")],
            tools=DEMO_TOOLS,
            expected_calls=[],
            should_abstain=True,
            abstention_reason="missing_required_param:priority",
            provenance=prov_ok,
        ),
        # Planted anomaly 1: disallowed license
        ToolCallingSample(
            sample_id="bad_license_001",
            messages=[Message(role="user", content="What is the weather in Paris?")],
            tools=DEMO_TOOLS,
            expected_calls=[ToolCall(name="get_weather", arguments={"city": "Paris"})],
            provenance=prov_bad_license,
        ),
        # Planted anomaly 2: labeling error (warehouse_id is string instead of int)
        ToolCallingSample(
            sample_id="bad_label_001",
            messages=[Message(role="user", content="Check stock for SKU-999 at warehouse seven.")],
            tools=DEMO_TOOLS,
            expected_calls=[
                ToolCall(
                    name="query_inventory", arguments={"sku": "SKU-999", "warehouse_id": "seven"}
                )
            ],
            provenance=prov_ok,
        ),
        # Planted anomaly 3: exact duplicate of clean_001
        ToolCallingSample(
            sample_id="dup_exact_001",
            messages=[Message(role="user", content="What is the weather in Hanoi in celsius?")],
            tools=DEMO_TOOLS,
            expected_calls=[
                ToolCall(name="get_weather", arguments={"city": "Hanoi", "unit": "celsius"})
            ],
            provenance=prov_ok,
        ),
        # Planted anomaly 4: near-duplicate of clean_003 (slight wording tweak)
        ToolCallingSample(
            sample_id="dup_near_001",
            messages=[
                Message(
                    role="user",
                    content="Open a high priority ticket titled GPU OOM on node 4 now",
                )
            ],
            tools=DEMO_TOOLS,
            expected_calls=[
                ToolCall(
                    name="create_ticket",
                    arguments={"title": "GPU OOM on node 4", "priority": "high"},
                )
            ],
            provenance=prov_ok,
        ),
    ]
    return samples
