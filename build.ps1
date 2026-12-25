# 一键编译脚本：生成对比测试程序 tsp_test.exe 与 实时桌面程序 tsp_app.exe
$ErrorActionPreference = "Stop"

Write-Host "[1/2] 编译极简对比测试程序 tsp_test.exe ..."
g++ -std=c++17 -O2 -Wall -Wextra `
    src/graph_model.cpp src/exact_and_bound.cpp src/heuristics.cpp `
    src/test_compare.cpp `
    -o tsp_test.exe
if ($LASTEXITCODE -ne 0) { throw "tsp_test.exe 编译失败" }

Write-Host "[2/2] 编译极简实时桌面界面 tsp_app.exe ..."
g++ -std=c++17 -O2 -Wall -Wextra -municode -mwindows `
    src/graph_model.cpp src/exact_and_bound.cpp src/heuristics.cpp `
    src/main_gui.cpp `
    -lgdi32 -lgdiplus -lcomctl32 `
    -o tsp_app.exe
if ($LASTEXITCODE -ne 0) { throw "tsp_app.exe 编译失败" }

Write-Host "编译完成！运行 .\tsp_app.exe 打开实时界面，运行 .\tsp_test.exe 查看分组对比结果。"
