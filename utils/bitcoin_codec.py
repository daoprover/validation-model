"""Pure-Python parsing of raw Bitcoin blocks and output-script address encoding.

Used by the block-scan dataset builder, which reads blocks from bitcoind's REST
interface instead of looking addresses up one by one.
"""

import hashlib
import struct

COINBASE_OUTPOINT_INDEX = 0xFFFFFFFF

_BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BECH32_CONST = 1
_BECH32M_CONST = 0x2BC830A3


def double_sha256(data):
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def read_compact_size(data, offset):
    first = data[offset]
    if first < 0xFD:
        return first, offset + 1
    if first == 0xFD:
        return struct.unpack_from("<H", data, offset + 1)[0], offset + 3
    if first == 0xFE:
        return struct.unpack_from("<I", data, offset + 1)[0], offset + 5
    return struct.unpack_from("<Q", data, offset + 1)[0], offset + 9


# --- address encoding -------------------------------------------------------

def base58check_encode(payload):
    data = payload + double_sha256(payload)[:4]
    number = int.from_bytes(data, "big")
    encoded = ""
    while number:
        number, remainder = divmod(number, 58)
        encoded = _BASE58_ALPHABET[remainder] + encoded
    leading_zeros = len(data) - len(data.lstrip(b"\0"))
    return "1" * leading_zeros + encoded


def _bech32_polymod(values):
    generator = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)
    checksum = 1
    for value in values:
        top = checksum >> 25
        checksum = (checksum & 0x1FFFFFF) << 5 ^ value
        for bit in range(5):
            if (top >> bit) & 1:
                checksum ^= generator[bit]
    return checksum


def _hrp_expand(hrp):
    return [ord(char) >> 5 for char in hrp] + [0] + [ord(char) & 31 for char in hrp]


def _convert_bits(data, from_bits, to_bits):
    accumulator = 0
    bits = 0
    result = []
    max_value = (1 << to_bits) - 1
    for value in data:
        accumulator = (accumulator << from_bits) | value
        bits += from_bits
        while bits >= to_bits:
            bits -= to_bits
            result.append((accumulator >> bits) & max_value)
    if bits:
        result.append((accumulator << (to_bits - bits)) & max_value)
    return result


def segwit_encode(hrp, witness_version, program):
    data = [witness_version] + _convert_bits(program, 8, 5)
    constant = _BECH32_CONST if witness_version == 0 else _BECH32M_CONST
    polymod = _bech32_polymod(_hrp_expand(hrp) + data + [0] * 6) ^ constant
    checksum = [(polymod >> 5 * (5 - index)) & 31 for index in range(6)]
    return hrp + "1" + "".join(_BECH32_CHARSET[value] for value in data + checksum)


def script_to_address(script, hrp="bc"):
    """Address for a mainnet output script, following Bitcoin Core.

    Returns ``None`` where Core reports no address: bare public keys (P2PK),
    bare multisig, OP_RETURN, non-standard scripts and witness v0 programs of
    invalid length.
    """
    length = len(script)
    if length == 25 and script[0] == 0x76 and script[1] == 0xA9 and script[2] == 0x14 \
            and script[23] == 0x88 and script[24] == 0xAC:
        return base58check_encode(b"\x00" + bytes(script[3:23]))
    if length == 23 and script[0] == 0xA9 and script[1] == 0x14 and script[22] == 0x87:
        return base58check_encode(b"\x05" + bytes(script[2:22]))
    if 4 <= length <= 42 and script[1] == length - 2:
        opcode = script[0]
        if opcode == 0x00:
            if length - 2 in (20, 32):
                return segwit_encode(hrp, 0, script[2:])
            return None
        if 0x51 <= opcode <= 0x60:
            return segwit_encode(hrp, opcode - 0x50, script[2:])
    return None


def _base58check_decode(address):
    number = 0
    for char in address:
        index = _BASE58_ALPHABET.find(char)
        if index < 0:
            return None
        number = number * 58 + index
    body = number.to_bytes((number.bit_length() + 7) // 8, "big")
    data = b"\0" * (len(address) - len(address.lstrip("1"))) + body
    if len(data) < 5 or double_sha256(data[:-4])[:4] != data[-4:]:
        return None
    return data[:-4]


def _segwit_decode(hrp, address):
    address = address.lower()
    separator = address.rfind("1")
    if address[:separator] != hrp or len(address) - separator < 7:
        return None
    try:
        data = [_BECH32_CHARSET.index(char) for char in address[separator + 1:]]
    except ValueError:
        return None
    witness_version = data[0]
    constant = _BECH32_CONST if witness_version == 0 else _BECH32M_CONST
    if _bech32_polymod(_hrp_expand(hrp) + data) != constant:
        return None
    accumulator, bits, program = 0, 0, []
    for value in data[1:-6]:
        accumulator = (accumulator << 5) | value
        bits += 5
        if bits >= 8:
            bits -= 8
            program.append((accumulator >> bits) & 0xFF)
    if bits >= 5 or (accumulator & ((1 << bits) - 1)):
        return None
    return witness_version, bytes(program)


def address_to_script(address, hrp="bc"):
    """Output script of a mainnet address (inverse of ``script_to_address``); ``None`` if invalid."""
    if not address:
        return None
    if address.lower().startswith(hrp + "1"):
        decoded = _segwit_decode(hrp, address)
        if decoded is None:
            return None
        witness_version, program = decoded
        if not 2 <= len(program) <= 40 or (witness_version == 0 and len(program) not in (20, 32)) \
                or witness_version > 16:
            return None
        script = bytes([0x50 + witness_version if witness_version else 0x00, len(program)]) + program
        return script if script_to_address(script, hrp) == address.lower() else None
    payload = _base58check_decode(address)
    if payload is None or len(payload) != 21:
        return None
    if payload[0] == 0x00:
        return b"\x76\xa9\x14" + payload[1:] + b"\x88\xac"
    if payload[0] == 0x05:
        return b"\xa9\x14" + payload[1:] + b"\x87"
    return None


# --- block parsing ----------------------------------------------------------

class RawTransaction:
    __slots__ = ("start", "end", "io_start", "io_end", "input_count", "outputs", "data")

    @property
    def size(self):
        return self.end - self.start

    def txid(self):
        data = self.data
        stripped = (
            data[self.start:self.start + 4]
            + data[self.io_start:self.io_end]
            + data[self.end - 4:self.end]
        )
        return double_sha256(stripped)[::-1].hex()


def parse_block(data):
    """Return ``(block_time, [RawTransaction, ...])`` for a serialized block."""
    block_time = struct.unpack_from("<I", data, 68)[0]
    tx_count, offset = read_compact_size(data, 80)
    transactions = []
    for _ in range(tx_count):
        tx = RawTransaction()
        tx.data = data
        tx.start = offset
        offset += 4
        segwit = data[offset] == 0 and data[offset + 1] != 0
        if segwit:
            offset += 2
        tx.io_start = offset
        input_count, offset = read_compact_size(data, offset)
        for _ in range(input_count):
            offset += 36
            script_length, offset = read_compact_size(data, offset)
            offset += script_length + 4
        output_count, offset = read_compact_size(data, offset)
        outputs = []
        for _ in range(output_count):
            value = struct.unpack_from("<q", data, offset)[0]
            script_length, offset = read_compact_size(data, offset + 8)
            outputs.append((value, data[offset:offset + script_length]))
            offset += script_length
        tx.io_end = offset
        if segwit:
            for _ in range(input_count):
                item_count, offset = read_compact_size(data, offset)
                for _ in range(item_count):
                    item_length, offset = read_compact_size(data, offset)
                    offset += item_length
        offset += 4
        tx.end = offset
        tx.input_count = input_count
        tx.outputs = outputs
        transactions.append(tx)
    if offset != len(data):
        raise ValueError(f"Block parse ended at {offset}, expected {len(data)}")
    return block_time, transactions


def parse_spent_outputs(data):
    """Parse bitcoind ``/rest/spenttxouts/<hash>.bin``.

    Layout: compact-size transaction count, then per transaction a
    compact-size input count followed by ``(int64 value, script)`` for each
    spent output. The coinbase entry is empty.
    """
    tx_count, offset = read_compact_size(data, 0)
    spent = []
    for _ in range(tx_count):
        input_count, offset = read_compact_size(data, offset)
        outputs = []
        for _ in range(input_count):
            value = struct.unpack_from("<q", data, offset)[0]
            script_length, offset = read_compact_size(data, offset + 8)
            outputs.append((value, data[offset:offset + script_length]))
            offset += script_length
        spent.append(outputs)
    if offset != len(data):
        raise ValueError(f"spenttxouts parse ended at {offset}, expected {len(data)}")
    return spent


def to_blockchain_info_tx(tx, spent_outputs, block_time, is_coinbase):
    """Build the blockchain.info ``rawaddr`` transaction layout from raw data."""
    if is_coinbase:
        inputs = [{"prev_out": {"n": COINBASE_OUTPOINT_INDEX, "value": 0}}]
        fee = 0
    else:
        inputs = [
            {"prev_out": {"addr": script_to_address(script), "value": value}}
            for value, script in spent_outputs
        ]
        fee = sum(value for value, _ in spent_outputs) - sum(value for value, _ in tx.outputs)
    return {
        "hash": tx.txid(),
        "time": block_time,
        "fee": fee,
        "size": tx.size,
        "inputs": inputs,
        "out": [
            {"addr": script_to_address(script), "value": value, "n": index}
            for index, (value, script) in enumerate(tx.outputs)
        ],
    }
