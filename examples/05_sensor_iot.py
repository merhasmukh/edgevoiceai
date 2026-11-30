"""
Example 05 — IoT Sensor Integration
======================================
Read live hardware sensor data during voice conversations.
The agent explains readings in natural language.

This example simulates a temperature + humidity sensor.
Swap `mock_reader` with your real Modbus / I2C / GPIO reader.

Requirements:
    pip install edgevoiceai
    export GEMINI_API_KEY="your-key-here"

Run:
    python examples/05_sensor_iot.py
"""

import random

from edgevoiceai import SensorTelemetryTool, ToolRegistry, VoiceAgent


# ── 1. Your sensor reader function (runs in a background thread) ──────────────
def read_dht22_sensor() -> dict:
    """
    Replace this with your actual sensor library call, e.g.:
        import adafruit_dht, board
        dht = adafruit_dht.DHT22(board.D4)
        return {"temperature_c": dht.temperature, "humidity_pct": dht.humidity}
    """
    temperature = round(random.uniform(22.0, 38.0), 1)
    humidity = round(random.uniform(40.0, 90.0), 1)
    soil_moisture = round(random.uniform(20.0, 80.0), 1)
    return {
        "temperature_c": temperature,
        "humidity_pct": humidity,
        "soil_moisture_pct": soil_moisture,
        "status": "success",
    }


# ── 2. Optional: custom JIT instruction per reading ───────────────────────────
def jit_instruction_for_reading(data: dict) -> str:
    temp = data.get("temperature_c", 0)
    moisture = data.get("soil_moisture_pct", 0)

    advice = []
    if temp > 35:
        advice.append("warn about heat stress on crops")
    if moisture < 30:
        advice.append("recommend watering immediately")
    elif moisture > 70:
        advice.append("warn about overwatering risk")

    if advice:
        return (
            f"After reporting sensor values, also {' and '.join(advice)}. "
            "Keep your response under 3 sentences."
        )
    return "Report sensor values clearly with units. Keep it under 2 sentences."


# ── 3. Create the sensor tool ─────────────────────────────────────────────────
sensor_tool = SensorTelemetryTool(
    name="read_field_sensors",
    description="Reads live temperature, humidity, and soil moisture from field sensors.",
    parameters_schema={
        "type": "OBJECT",
        "properties": {},
    },
    reader_func=read_dht22_sensor,
    client_event_type="field_sensor_reading",
    jit_instruction_builder=jit_instruction_for_reading,
)

agent = VoiceAgent(
    system_instruction=(
        "You are a smart farming assistant. "
        "When asked about field conditions, always read the live sensors first."
    ),
    tools=[sensor_tool],
)

agent.run()
