-- Find near-continuous (24/7) WSPR transmitters, the WSPRSonde signature. Run on wspr.live (db1.wspr.live) or wspr.rocks.
-- Slot coverage = distinct 2-minute slots in which anybody decoded the transmitter / slots in the window (180 for 6 h).
-- Do NOT rank by frequency spread: wspr.rx frequency is integer Hz and each receiver's clock error (several Hz)
-- dominates; one WW0WWV transmission is logged anywhere from 7039999 to 7040100 Hz.
SELECT tx_sign, count() AS bands_cov, groupArray(band) AS bands, round(avg(c), 2) AS cov,
       any(g) AS grid, sum(s) AS spots, groupUniqArray(p) AS pw
FROM (
    SELECT tx_sign, band, uniqExact(time) / 180 AS c, any(tx_loc) AS g, count() AS s, any(power) AS p
    FROM wspr.rx
    WHERE time > now() - INTERVAL 6 HOUR AND code = 1
    GROUP BY tx_sign, band
    HAVING c >= 0.6
)
GROUP BY tx_sign
HAVING bands_cov >= 2
ORDER BY bands_cov DESC, cov DESC
LIMIT 60
FORMAT TSVWithNames
