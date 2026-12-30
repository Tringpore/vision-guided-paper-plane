"""GP8413 DAC over I2C: turns command values into the voltages that stand in
for the transmitter's joysticks.

From the course's Pi setup slides (CDE_02): device 0x58 on I2C bus 1, two
channels, 15-bit. Register 0x01 = output range (0x00 -> 0-5 V); channel ch
is written as a 16-bit word to register 0x02 + 2*ch, value code << 1.
VOUT = 5 V x code / 32767. The slides cap the code at 21626 (= 3.3 V) - that
cap is enforced here, whatever the caller asks for.
"""

ADDRESS = 0x58
FULL_SCALE_V = 5.0
FULL_SCALE_CODE = 32767
MAX_V = 3.3                                   # hard cap (slides: code 21626)
MAX_CODE = int(FULL_SCALE_CODE * MAX_V / FULL_SCALE_V)    # 21626


def volts_to_code(v):
    """DAC code for a voltage, clamped to 0 .. MAX_V."""
    v = min(max(float(v), 0.0), MAX_V)
    return min(int(round(v / FULL_SCALE_V * FULL_SCALE_CODE)), MAX_CODE)


class GP8413:
    """The real DAC. Needs I2C enabled and smbus2 installed (only on the Pi)."""

    def __init__(self, bus=1, address=ADDRESS):
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.address = address
        self.bus.write_byte_data(address, 0x01, 0x00)     # 0-5 V output range

    def set_volts(self, channel, v):
        code = volts_to_code(v)
        self.bus.write_word_data(self.address, 0x02 + 2 * channel, code << 1)
        return code

    def close(self):
        self.bus.close()


class DryRunDAC:
    """Stand-in that only remembers what it would have written (testing, replays)."""

    def __init__(self):
        self.volts = {0: None, 1: None}
        self.writes = 0

    def set_volts(self, channel, v):
        code = volts_to_code(v)
        self.volts[channel] = code * FULL_SCALE_V / FULL_SCALE_CODE
        self.writes += 1
        return code

    def close(self):
        pass
