#!/usr/bin/env python3
"""Run a test command with its own time trace in the test's temporary directory.

Runtime commands also write GPU timings next to the trace, in gpu_timings.json.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile


def compile_output(command, output_dir):
    output = None
    arguments = iter(command[1:])
    for argument in arguments:
        if argument in ("-Fo", "/Fo", "-o"):
            output = next(arguments, None)
        elif argument.startswith(("-Fo", "/Fo")):
            output = argument[3:]
    if not output:
        return None
    output = os.path.abspath(output)
    profile_dir = os.path.abspath(output_dir)
    if profile_dir.endswith(".profiles"):
        temporary = profile_dir[: -len(".profiles")]
        if output == temporary or any(
            output.startswith(temporary + suffix) for suffix in (os.sep, ".", "-", "_")
        ):
            return ("%t" + output[len(temporary) :]).replace(os.sep, "/")
    return os.path.relpath(output).replace(os.sep, "/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("compile", "runtime"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")

    option = "-ftime-trace" if args.kind == "compile" else "-time-trace"
    try:
        if not any(
            arg.split("=", 1)[0] in (option, "-" + option) for arg in command[1:]
        ):
            os.makedirs(args.output_dir, exist_ok=True)
            trace_dir = tempfile.mkdtemp(prefix=args.kind + "-", dir=args.output_dir)
            command.append(option + "=" + os.path.join(trace_dir, "trace.json"))
            # GPU timestamps go in a file of their own: they use the GPU's
            # clock, which the CPU trace's hierarchy can't be mixed with.
            if args.kind == "runtime" and not any(
                arg.split("=", 1)[0] in ("-gpu-timings", "--gpu-timings")
                for arg in command[1:]
            ):
                command.append(
                    "-gpu-timings=" + os.path.join(trace_dir, "gpu_timings.json")
                )
            metadata = {
                "argv": command,
                "cwd": os.getcwd(),
                "output": (
                    compile_output(command, args.output_dir)
                    if args.kind == "compile"
                    else None
                ),
            }
            with open(
                os.path.join(trace_dir, "command.json"), "w", encoding="utf-8"
            ) as stream:
                json.dump(metadata, stream, indent=2)
                stream.write("\n")
        if os.name == "nt":
            # exec on Windows starts a new process and exits with 0 right away,
            # so lit would move on early and never see the command fail.
            return subprocess.run(command).returncode
        os.execvp(command[0], command)
    except OSError as error:
        parser.exit(1, f"profiling error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
