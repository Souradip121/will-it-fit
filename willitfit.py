"""Estimate whether a local LLM fits in a given amount of RAM or VRAM."""

import argparse
import math
import sys
from dataclasses import dataclass
from fractions import Fraction

GIB = 1024 ** 3
KIB = 1024
MAX_INPUT = 10 ** 9  # sanity limit for every number typed by the user
YES_SHARE = Fraction(9, 10)  # "yes" means at least 10% of memory stays free


@dataclass(frozen=True)
class Model:
    """The numbers that decide how much memory a model needs."""

    params_billions: Fraction
    bits_per_weight: Fraction
    layers: int
    kv_heads: int
    head_dim: int
    kv_bits: Fraction = Fraction(16)
    overhead_gib: Fraction = Fraction(1, 2)

    def weights_bytes(self):
        return self.params_billions * 10 ** 9 * self.bits_per_weight / 8

    def kv_bytes_per_token(self):
        # The 2 is for one key and one value vector per layer.
        values = 2 * self.layers * self.kv_heads * self.head_dim
        return values * self.kv_bits / 8

    def overhead_bytes(self):
        return self.overhead_gib * GIB

    def total_bytes(self, context):
        kv_cache = self.kv_bytes_per_token() * context
        return self.weights_bytes() + kv_cache + self.overhead_bytes()

    def max_context(self, memory_bytes):
        """Return the most tokens that fit in memory_bytes, or 0 if none do."""
        free = memory_bytes - self.weights_bytes() - self.overhead_bytes()
        return max(0, math.floor(free / self.kv_bytes_per_token()))


def verdict(total_bytes, memory_bytes):
    """Return "yes", "tight" or "no"."""
    if total_bytes <= memory_bytes * YES_SHARE:
        return "yes"
    if total_bytes <= memory_bytes:
        return "tight"
    return "no"


def format_context(tokens):
    return f"{tokens} tokens" if tokens else "none"


def build_report(model, context, memory_bytes):
    """Return the text shown to the user."""
    per_token = model.kv_bytes_per_token()
    total = model.total_bytes(context)
    used = float(total / memory_bytes)

    def row(label, size, note=""):
        return f"{label:<10}{float(size / GIB):>10.2f} GiB{note}"

    kv_note = f"  ({context} tokens at {float(per_token / KIB):.1f} KiB each)"
    largest = model.max_context(memory_bytes)
    largest_yes = model.max_context(memory_bytes * YES_SHARE)
    return "\n".join([
        row("Weights", model.weights_bytes()),
        row("KV cache", per_token * context, kv_note),
        row("Overhead", model.overhead_bytes()),
        row("Total", total),
        row("Memory", memory_bytes, f"  ({used:.1%} used)"),
        "",
        f"Fits: {verdict(total, memory_bytes)}",
        f"Largest context that fits: {format_context(largest)}",
        f"Largest context for a yes: {format_context(largest_yes)}",
    ])


def non_negative_number(text):
    """Parse a decimal exactly, so results at the limit are not rounded."""
    approximate = float(text)  # also rejects text that is not a number
    if not 0 <= approximate <= MAX_INPUT:
        raise argparse.ArgumentTypeError(
            f"{text} is not between 0 and {MAX_INPUT}")
    return Fraction(text) if approximate else Fraction(0)


def positive_number(text):
    number = non_negative_number(text)
    if number == 0:
        raise argparse.ArgumentTypeError("must be more than 0")
    return number


def positive_int(text):
    number = int(text)
    if not 1 <= number <= MAX_INPUT:
        raise argparse.ArgumentTypeError(
            f"{text} is not between 1 and {MAX_INPUT}")
    return number


def build_parser():
    parser = argparse.ArgumentParser(
        prog="willitfit.py",
        description="Estimate whether a local LLM fits in RAM or VRAM.",
        epilog="Exit code: 0 for yes or tight, 1 for no, 2 for bad input.")
    add = parser.add_argument
    add("--params", type=positive_number, required=True,
        help="parameters in billions, for example 8")
    add("--bits", type=positive_number, required=True,
        help="average bits per weight, for example 4.5")
    add("--context", type=positive_int, required=True,
        help="context length in tokens")
    add("--layers", type=positive_int, required=True,
        help="number of transformer layers")
    add("--hidden", type=positive_int, required=True,
        help="hidden size")
    add("--heads", type=positive_int, required=True,
        help="number of attention heads")
    add("--kv-heads", type=positive_int,
        help="number of key/value heads (default: same as --heads)")
    add("--head-dim", type=positive_int,
        help="size of one head (default: hidden size / heads)")
    add("--kv-bits", type=positive_number, default=Fraction(16),
        help="bits per KV cache value (default: 16)")
    add("--overhead", type=non_negative_number, default=Fraction(1, 2),
        help="extra memory in GiB for buffers and runtime (default: 0.5)")
    add("--memory", type=positive_number, required=True,
        help="available RAM or VRAM in GiB")
    return parser


def model_from_args(args, parser):
    """Fill in defaults, check the head settings and build a Model."""
    kv_heads = args.kv_heads or args.heads
    if kv_heads > args.heads:
        parser.error("--kv-heads cannot be more than --heads")
    head_dim = args.head_dim
    if head_dim is None:
        if args.hidden % args.heads:
            parser.error("--hidden does not divide evenly by --heads; "
                         "set --head-dim")
        head_dim = args.hidden // args.heads
    return Model(
        params_billions=args.params,
        bits_per_weight=args.bits,
        layers=args.layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        kv_bits=args.kv_bits,
        overhead_gib=args.overhead,
    )


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    model = model_from_args(args, parser)
    memory_bytes = args.memory * GIB
    print(build_report(model, args.context, memory_bytes))
    fits = verdict(model.total_bytes(args.context), memory_bytes) != "no"
    return 0 if fits else 1


if __name__ == "__main__":
    sys.exit(main())
