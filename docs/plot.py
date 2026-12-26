"""Run python -m docs.plot from the checkout to regenerate the README figure."""

from pathlib import Path

from lora_xray.benchmark import measurements, report


def plot():
    result = report()
    rows = measurements()["holdout"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="430" viewBox="0 0 1000 430">',
        "<title>Three-step probe against two outcomes on 18 held-out FLUX.1 adapters</title>",
        '<rect width="1000" height="430" rx="16" fill="#f6f7f4"/>',
        '<g font-family="system-ui,sans-serif" font-size="15" fill="#33463e">',
        '<text x="42" y="40" font-weight="700" font-size="17">FLUX.1-dev   /   18 held-out LoRAs</text>',
        '<text x="956" y="40" text-anchor="end">Each point represents one adapter</text>',
    ]
    for left, key, title, color, ticks in [
        (84, "drift", "Structural drift", "#08755e", [0.3, 0.4, 0.5, 0.6, 0.7]),
        (566, "prompt_proxy", "Prompt deviation proxy", "#ae4928", [-2, -1, 0, 1, 2]),
    ]:
        rho = result["holdout"]["low"][f"rho_{key}"]
        svg.append(f'<text x="{left}" y="88" font-size="20" font-weight="600">{title}</text>')
        svg.append(
            f'<text x="{left + 385}" y="88" fill="{color}" text-anchor="end" '
            f'font-size="19">ρ = {rho:.4f}</text>'
        )
        for i, tick in enumerate(ticks):
            y = 335 - 55 * i
            svg.append(f'<path d="M{left} {y}h385" stroke="#cfdbd5"/>')
            svg.append(f'<text x="{left - 12}" y="{y + 5}" text-anchor="end">{tick}</text>')
        for i in range(7):
            x = left + i * 385 / 6
            svg.append(
                f'<text x="{x:.2f}" y="362" text-anchor="middle">{0.05 * (1 + i):.2f}</text>'
            )
        for index, row in enumerate(rows, 1):
            x = left + 385 * (row["low"] - 0.05) / 0.30
            y = 335 - 220 * (row[key] - ticks[0]) / (ticks[-1] - ticks[0])
            svg.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6.2" stroke="#fff" '
                f'fill="{color}" fill-opacity=".84"><title>H{index:02}</title></circle>'
            )
        svg.append(
            f'<text x="{left + 192}" y="399" text-anchor="middle">Early low-frequency score</text>'
        )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    Path(__file__).with_name("holdout.svg").write_text(plot(), encoding="utf-8")
