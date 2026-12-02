import argparse
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

from .assessment import assess_packet
from .decision import decide
from .models import OperationalError
from .observability import configure_logging
from .reader import read_packet

logger = logging.getLogger(__name__)


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, "error: Invalid command arguments; use --help for usage.\n")


def write_report(path: Path, content: str):
    temporary = None
    logger.debug("output.atomic_write_started")
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".ai-approval-",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        logger.debug("output.atomic_write_completed")
    except OSError:
        raise OperationalError("output_error", "Could not write the report.") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None, *, client=None) -> int:
    parser = ArgumentParser(description="Assess one prior authorization PDF packet.")
    parser.add_argument("--output", type=Path, help="Write validated JSON atomically to this path")
    parser.add_argument(
        "--log-level",
        choices=("INFO", "DEBUG"),
        default="INFO",
        help="Logging verbosity on stderr (default: INFO)",
    )
    parser.add_argument("pdfs", type=Path, nargs="+", metavar="PDF")
    args = parser.parse_args(argv)
    with configure_logging(args.log_level):
        return run(args, client=client)


def run(args, *, client=None) -> int:
    started = time.monotonic()
    stage = "input"
    logger.info(
        "process.started step=read_input documents=%d log_level=%s", len(args.pdfs), args.log_level
    )
    try:
        if args.output and any(args.output.resolve() == path.resolve() for path in args.pdfs):
            raise OperationalError("output_error", "Output must not overwrite an input PDF.")
        packet = read_packet(args.pdfs)
        pages = sum(len(source.pages) for source in packet.sources)
        logger.info(
            "input.reading_completed documents=%d pages=%d elapsed_seconds=%.3f",
            len(packet.sources),
            pages,
            time.monotonic() - started,
        )
        logger.info(
            "input.validation_completed forms=%d essential_issues=%d "
            "optional_issues=%d coverage_issues=%d",
            sum(source.titled_form for source in packet.sources),
            len(packet.essential_issues),
            len(packet.optional_issues),
            len(packet.coverage_issues),
        )
        stage = "assessment"
        if packet.form is not None:
            logger.info("assessment.started attachments=%d", len(packet.attachments))
            assessment = assess_packet(packet, client=client)
            logger.info("assessment.completed")
        else:
            logger.info("assessment.skipped reason=form_count")
            assessment = None
        stage = "decision"
        case = decide(packet, assessment)
        logger.info("decision.completed status=%s", case.recommendation.status)
        stage = "output"
        report = case.to_report()
        content = report.model_dump_json(indent=2) + "\n"
        if args.output:
            write_report(args.output, content)
        else:
            sys.stdout.write(content)
        logger.info(
            "output.completed destination=%s",
            "file" if args.output else "stdout",
        )
        logger.info(
            "completed documents=%d pages=%d elapsed_seconds=%.3f",
            len(packet.sources),
            pages,
            time.monotonic() - started,
        )
        return 0
    except OperationalError as error:
        logger.error("stage=%s category=%s: %s", stage, error.category, str(error))
        return 1
    except Exception:
        logger.error("stage=%s category=unexpected_error: Operation failed.", stage)
        return 1
