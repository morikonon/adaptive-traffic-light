"""report.md -> report.pdf (needs the `markdown` package and Google Chrome)."""
import os
import subprocess
import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """@page{size:A4;margin:13mm 14mm}
body{font-family:-apple-system,Helvetica,Arial,sans-serif;font-size:9.6pt;line-height:1.38;color:#111}
h1{font-size:15pt;margin:0 0 3px}h2{font-size:11.5pt;margin:11px 0 3px;border-bottom:1px solid #ccc}
p,li{margin:3px 0}ul{padding-left:17px;margin:3px 0}
table{border-collapse:collapse;margin:5px 0;width:100%}th,td{border:1px solid #bbb;padding:2px 6px;text-align:left;vertical-align:top}
th{background:#f0f0f0}img.wide{width:88%;display:block;margin:4px auto}
.row{display:flex;gap:8px;margin:5px 0;align-items:center}.row img{width:50%}
.cap{font-size:8.4pt;color:#444;margin:0 0 6px}code{font-size:8.6pt}"""

body = markdown.markdown(open(os.path.join(HERE, "report.md")).read(), extensions=["tables", "md_in_html"])
html_path = os.path.join(HERE, "report.html")
with open(html_path, "w") as f:
    f.write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>RL Endterm: Adaptive Traffic Light</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")
subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={os.path.join(HERE, 'report.pdf')}", f"file://{html_path}"],
               check=True, stderr=subprocess.DEVNULL)
os.remove(html_path)
print("written report/report.pdf")
