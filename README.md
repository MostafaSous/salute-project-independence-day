# Salute Project — Independence Day

Arduino sketch used for the RMC Independence Day display. Listens over serial for `LED_ON` / `LED_OFF` commands and toggles an LED accordingly.

## Wiring
| Component | Pin |
|-----------|-----|
| LED (+ 220Ω resistor) | D9 |

## Serial Commands
| Command | Action |
|---------|--------|
| `LED_ON` | Turns LED on |
| `LED_OFF` | Turns LED off |

Serial baud rate: **115200**

## Usage
Flash the sketch, then send commands from any serial terminal or Python script:
```python
import serial
ser = serial.Serial('/dev/cu.usbmodemXXXX', 115200)
ser.write(b'LED_ON\n')
```
