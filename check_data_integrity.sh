#!/bin/bash
# Data integrity check for PEI multi-scale experiments

cd ~/Voyager || { echo "Error: cannot cd to ~/Voyager"; exit 1; }

echo "============================================================"
echo "  PEI Multi-Scale Data Integrity Check"
echo "  $(date)"
echo "============================================================"

echo ""
echo "===== PEI 60 ====="
ls -l ckpt_phase3/with_regulation/ 2>/dev/null || echo "Directory missing"
echo "--- CSV line counts ---"
wc -l ckpt_phase3/with_regulation/*.csv 2>/dev/null || echo "No CSV found"
echo "--- Head of complexity_regulation.csv ---"
head -5 ckpt_phase3/with_regulation/complexity_regulation.csv 2>/dev/null || echo "File missing"

echo ""
echo "===== PEI 360 ====="
ls -l interationsData/with_regulation-360/ 2>/dev/null || echo "Directory missing"
echo "--- CSV line counts ---"
wc -l interationsData/with_regulation-360/*.csv 2>/dev/null || echo "No CSV found"
echo "--- Head ---"
head -5 interationsData/with_regulation-360/*.csv 2>/dev/null || echo "No CSV"

echo ""
echo "===== PEI 1200 ====="
ls -l interationsData/with_regulation1200/ 2>/dev/null || echo "Directory missing"
echo "--- CSV line counts ---"
wc -l interationsData/with_regulation1200/*.csv 2>/dev/null || echo "No CSV found"
echo "--- Head ---"
head -5 interationsData/with_regulation1200/*.csv 2>/dev/null || echo "No CSV"

echo ""
echo "============================================================"
echo "  Baseline directories"
echo "============================================================"

for method in plan_and_act odyssey voyager reflexion react; do
    echo ""
    echo "===== ${method^^} ====="
    
    # 60
    dir60="ckpt_${method}_comparison"
    if [ "$method" = "voyager" ]; then
        dir60="ckpt_voyager_baseline"
    fi
    echo "--- 60: $dir60 ---"
    if [ -d "$dir60" ]; then
        ls -l "$dir60"/
        wc -l "$dir60"/*.csv 2>/dev/null || echo "No CSV"
    else
        echo "Directory missing: $dir60"
    fi
    
    # 360
    dir360="interationsData/ckpt_${method}_comparison-360"
    if [ "$method" = "voyager" ]; then
        dir360="interationsData/ckpt_voyager_baseline-360"
    fi
    echo "--- 360: $dir360 ---"
    if [ -d "$dir360" ]; then
        ls -l "$dir360"/
        wc -l "$dir360"/*.csv 2>/dev/null || echo "No CSV"
    else
        echo "Directory missing: $dir360"
    fi
    
    # 1200
    dir1200="interationsData/ckpt_${method}_comparison-1200"
    if [ "$method" = "voyager" ]; then
        dir1200="interationsData/ckpt_voyager_baseline-1200"
    fi
    echo "--- 1200: $dir1200 ---"
    if [ -d "$dir1200" ]; then
        ls -l "$dir1200"/
        wc -l "$dir1200"/*.csv 2>/dev/null || echo "No CSV"
    else
        echo "Directory missing: $dir1200"
    fi
done

echo ""
echo "============================================================"
echo "  Extra: PEI CSV content samples (first 5 lines)"
echo "============================================================"
echo "--- PEI 60 complexity_regulation.csv ---"
head -5 ckpt_phase3/with_regulation/complexity_regulation.csv 2>/dev/null
echo ""
echo "--- PEI 360 ---"
head -5 interationsData/with_regulation-360/*.csv 2>/dev/null
echo ""
echo "--- PEI 1200 ---"
head -5 interationsData/with_regulation1200/*.csv 2>/dev/null

echo ""
echo "============================================================"
echo "  Done. Please copy the entire output and send it back."
echo "============================================================"