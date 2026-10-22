"""OrganoCa - automated Fluo-4 calcium-imaging analysis of organoids (Nikon .nd2 time series).

Pipeline (mirrors the manual FIJI protocol, steps 10-18, but for every cell):
    read .nd2 -> drift check -> projections / activity maps -> cell segmentation
    -> background ROI -> per-cell mean intensity matrix -> background subtraction
    -> dF/F0 -> event (peak) detection -> per-cell and per-recording metrics.
"""

__version__ = "0.4.0"
