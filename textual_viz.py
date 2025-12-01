#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def iter_jsonl_lines(file_path: Path) -> Iterable[Tuple[int, Dict[str, Any]]]:
	"""
	Stream JSON objects from a JSONL file. Yields (line_no, obj).
	Skips malformed lines with a brief stderr note.
	"""
	with file_path.open("r", encoding="utf-8") as f:
		for idx, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			try:
				yield idx, json.loads(line)
			except Exception as e:
				sys.stderr.write(f"[warn] {file_path.name}:{idx} invalid JSON ({e})\n")
				continue


def first_text_from_content(content: Any) -> str:
	"""
	Extract the first text segment from a 'content' field that may be:
	- list of segments with {'type': 'text', 'text': '...'}
	- direct string
	- other shapes -> return empty string
	"""
	if isinstance(content, str):
		return content
	if isinstance(content, list):
		for seg in content:
			if isinstance(seg, dict):
				text = seg.get("text")
				if isinstance(text, str):
					return text
	return ""


def truncate_text(text: str, max_len: int) -> str:
	if len(text) <= max_len:
		return text
	return text[: max_len - 1] + "…"

def one_line(text: str) -> str:
	"""
	Make a single-line preview: replace newlines and carriage returns with spaces.
	"""
	return text.replace("\n", " ").replace("\r", " ")


def extract_final_message(messages: List[Dict[str, Any]]) -> Optional[str]:
	"""
	Find the assistant's final message (channel == 'final' if present),
	falling back to the last assistant message without a recipient/tool call.
	"""
	final_text: Optional[str] = None
	for msg in messages:
		if msg.get("role") == "assistant" and msg.get("channel") == "final":
			final_text = first_text_from_content(msg.get("content"))
			if final_text:
				return final_text
	# Fallback: last assistant without tool recipient
	for msg in reversed(messages):
		if msg.get("role") == "assistant" and not msg.get("recipient"):
			txt = first_text_from_content(msg.get("content"))
			if txt:
				return txt
	return None


def render_trajectory(
	record: Dict[str, Any],
	max_reason_len: int,
	max_tool_args_len: int,
	max_tool_output_len: int,
	max_steps: Optional[int],
) -> str:
	"""
	Render a textual visualization of a single trajectory record.
	"""
	qid = record.get("qid")
	question = record.get("question", "")
	answer = record.get("answer")
	messages = record.get("messages", [])

	lines: List[str] = []
	lines.append(f"QID: {qid}")
	lines.append(f"Question: {question}")
	if answer:
		lines.append(f"Gold Answer: {answer}")

	step_no = 0
	for i, msg in enumerate(messages):
		role = msg.get("role")
		channel = msg.get("channel")
		recipient = msg.get("recipient")
		name = msg.get("name")

		# Show user query (first occurrence)
		if role == "user":
			user_txt = first_text_from_content(msg.get("content"))
			if user_txt:
				lines.append(f"\nUser:")
				lines.append(f"  {truncate_text(one_line(user_txt), max_reason_len)}")
			continue

		# Summarize chain-of-thought / analysis (brief)
		if role == "assistant" and channel in ("analysis", "commentary") and not recipient:
			thought = first_text_from_content(msg.get("content"))
			if thought:
				lines.append(f"\nAssistant thought:")
				lines.append(f"  {truncate_text(one_line(thought), max_reason_len)}")
			continue

		# Tool call
		if role == "assistant" and recipient:
			step_no += 1
			if max_steps is not None and step_no > max_steps:
				break
			args_text = first_text_from_content(msg.get("content"))
			lines.append(f"\nStep {step_no}: call {recipient}")
			if args_text:
				lines.append(f"  Args: {truncate_text(one_line(args_text), max_tool_args_len)}")

			# Try to find immediate next 'tool' message as the response
			if i + 1 < len(messages) and messages[i + 1].get("role") == "tool":
				tool_msg = messages[i + 1]
				tool_name = tool_msg.get("name") or recipient
				tool_out = first_text_from_content(tool_msg.get("content"))
				if tool_out:
					tool_out_one_line = tool_out.splitlines()
					# Take 8 lines, joined; then truncate
					preview = "\n".join(tool_out_one_line[:8])
					preview = truncate_text(preview, max_tool_output_len)
					lines.append(f"  -> {tool_name} output:")
					for ln in preview.splitlines():
						lines.append(f"     {ln}")
			continue

	# Final answer from trajectory
	final_msg = extract_final_message(messages)
	if final_msg:
		lines.append(f"\nAssistant final:")
		lines.append(truncate_text(final_msg.strip(), max_reason_len))

	return "\n".join(lines)


def collect_files(target_dir: Path) -> List[Path]:
	return sorted(target_dir.glob("*.jsonl"))


def main() -> None:
	parser = argparse.ArgumentParser(description="Textual visualization for LLM search-tool trajectories (JSONL).")
	parser.add_argument(
		"--dir",
		type=str,
		required=True,
		help="Directory containing JSONL shards (e.g., results/.../gptoss_120b_high_dense_retrieval/)",
	)
	parser.add_argument("--max-records", type=int, default=3, help="Limit number of records to display across files.")
	parser.add_argument("--max-steps", type=int, default=10, help="Limit number of tool-call steps per record.")
	parser.add_argument("--max-reason-len", type=int, default=800, help="Max characters for reasoning/final text.")
	parser.add_argument("--max-tool-args-len", type=int, default=320, help="Max characters for tool arguments display.")
	parser.add_argument("--max-tool-output-len", type=int, default=1200, help="Max characters for tool output preview.")

	args = parser.parse_args()
	target = Path(args.dir).expanduser()
	if not target.exists() or not target.is_dir():
		sys.stderr.write(f"[error] Directory not found: {target}\n")
		sys.exit(1)

	files = collect_files(target)
	if not files:
		sys.stderr.write(f"[error] No JSONL files found in: {target}\n")
		sys.exit(1)

	remaining = args.max_records
	for fp in files:
		if remaining <= 0:
			break
		for _, obj in iter_jsonl_lines(fp):
			print("=" * 80)
			print(render_trajectory(
				obj,
				max_reason_len=args.max_reason_len,
				max_tool_args_len=args.max_tool_args_len,
				max_tool_output_len=args.max_tool_output_len,
				max_steps=args.max_steps,
			))
			remaining -= 1
			if remaining <= 0:
				break


if __name__ == "__main__":
	main()


