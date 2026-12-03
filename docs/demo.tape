# Records docs/demo.gif. From the repo root: uv sync && vhs docs/demo.tape
Output docs/demo.gif
Require uv

Set Shell bash
Set FontSize 14
Set Width 1000
Set Height 500
Set Padding 20
Set Theme "Catppuccin Mocha"
Set TypingSpeed 25ms
Set Framerate 12
Set WaitTimeout 90s

Hide
# warm the import cache so the visible run shows normal timing
Type "uv run pytest -q 04_attention 05_multi_head_attention 09_adam >/dev/null 2>&1; export PS1='$ ' && clear"
Enter
Sleep 15s
Show

Type "# NumPy/PyTorch implementations, each checked against torch"
Enter
Type "uv run pytest -vv --no-header -p no:cacheprovider 04_attention 05_multi_head_attention 09_adam"
Enter
Wait+Screen /passed in/
Sleep 4s
