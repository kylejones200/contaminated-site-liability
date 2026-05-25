"""Phase I screening + NPWGD play-type liability analog."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from usgs_npwgd.analytics import contingency_odds_ratio
from usgs_npwgd.duckdb_io import require_db
from usgs_npwgd.reporting import export_metrics, log_dataframe
from usgs_npwgd.runner import npwgd_fetch
from usgs_npwgd.tutorial_config import TutorialConfig, load_config

logger = logging.getLogger(__name__)


def screen_properties(
    property_ids: list[str],
    phase1: pd.DataFrame,
    hist: pd.DataFrame,
    rec: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for pid in property_ids:
        hits = phase1.loc[(phase1["property_id"] == pid) & phase1["listing"].eq("Yes")]
        uses = hist.loc[hist["property_id"] == pid]
        concern = uses["use"].str.contains("Industrial|Gas|Dry", case=False, na=False).sum()
        recs = rec.loc[(rec["property_id"] == pid) & rec["rec_flag"]]
        rows.append(
            {
                "property_id": pid,
                "database_hits": len(hits),
                "historical_concerns": int(concern),
                "rec_count": len(recs),
                "bfpp_eligible": len(recs) == 0 and hits.empty,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config(Path(__file__))
    cfg.configure_logging()
    require_db()
    logger.info("=== %s ===", cfg.run.get("title", "Phase I Screening"))

    phase1 = pd.read_csv(cfg.data_path("phase1"))
    hist = pd.read_csv(cfg.data_path("historical"))
    rec = pd.read_csv(cfg.data_path("rec"))
    pids = list(cfg.param("property_ids", ["P001", "P002", "P003"]))

    log_dataframe("Synthetic property screening", screen_properties(pids, phase1, hist, rec))
    play = npwgd_fetch(cfg).head(10)
    log_dataframe("NPWGD play-type screening", play)
    if len(play) >= 2:
        hi, lo = play.iloc[0], play.iloc[-1]
        table = pd.DataFrame(
            [
                [hi["high_tds_count"], hi["n"] - hi["high_tds_count"]],
                [lo["high_tds_count"], lo["n"] - lo["high_tds_count"]],
            ],
            index=[hi["play_type"], lo["play_type"]],
            columns=["high_tds", "not_high"],
        )
        stats = contingency_odds_ratio(table)
        logger.info(
            "Play-type liability analog: OR(high TDS)=%.2f chi² p=%.2e (%s vs %s)",
            stats["odds_ratio"],
            stats["chi2_p"],
            hi["play_type"],
            lo["play_type"],
        )
        export_metrics(
            {
                "odds_ratio_high_tds": stats["odds_ratio"],
                "chi2_p": stats["chi2_p"],
                "play_high": hi["play_type"],
                "play_low": lo["play_type"],
            },
            cfg.data_dir / "liability_analytics.csv",
        )


if __name__ == "__main__":
    main()
