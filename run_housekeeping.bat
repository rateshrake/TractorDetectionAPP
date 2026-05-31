@echo off
:: ==============================================================================
:: Windows Task Scheduler Housekeeping Automation Wrapper
:: ==============================================================================
:: This batch script changes directory into the project folder, executes
:: the db_archiver housekeeping tool, and logs all outcomes to a file.
:: Schedule this to run once every 3 months.
:: ==============================================================================

cd /d "%~dp0"

# Create archives directory if it does not exist
if not exist archives mkdir archives

echo ============================================================================== >> archives\housekeeping.log
echo Housekeeping Run Initiated: %DATE% %TIME% >> archives\housekeeping.log
echo ============================================================================== >> archives\housekeeping.log

python db_archiver.py --days 90 >> archives\housekeeping.log 2>&1

echo. >> archives\housekeeping.log
echo Housekeeping Run Completed: %DATE% %TIME% >> archives\housekeeping.log
echo ============================================================================== >> archives\housekeeping.log
echo. >> archives\housekeeping.log
