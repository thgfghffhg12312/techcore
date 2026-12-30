@echo off
echo Building TechCore project...
echo.

cargo build --workspace

if %ERRORLEVEL% == 0 (
    echo.
    echo Build successful!
) else (
    echo.
    echo Build failed!
    exit /b 1
)

echo.
echo Running tests...
echo.

cargo test --workspace

if %ERRORLEVEL% == 0 (
    echo.
    echo All tests passed!
) else (
    echo.
    echo Some tests failed!
    exit /b 1
)

echo.
echo Project build and test completed successfully!