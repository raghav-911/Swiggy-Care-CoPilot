$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

Add-Type -AssemblyName System.Net.Http
$client = [System.Net.Http.HttpClient]::new()
$results = [System.Collections.Generic.List[object]]::new()

function Invoke-LoggedPost {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][hashtable]$Body
    )

    $json = ConvertTo-Json -InputObject $Body -Depth 20 -Compress
    $content = [System.Net.Http.StringContent]::new(
        $json,
        [System.Text.Encoding]::UTF8,
        "application/json"
    )
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    $response = $client.PostAsync("http://127.0.0.1:8000$Path", $content).GetAwaiter().GetResult()
    $timer.Stop()
    $responseText = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
    try {
        $responseObject = ConvertFrom-Json -InputObject $responseText
    }
    catch {
        throw "POST $Path returned HTTP $([int]$response.StatusCode) with a non-JSON response: $responseText. Check the Uvicorn window for the server traceback."
    }

    return [pscustomobject]@{
        Path = $Path
        Status = [int]$response.StatusCode
        Milliseconds = [math]::Round($timer.Elapsed.TotalMilliseconds, 3)
        Request = $Body
        Response = $responseObject
    }
}

try {
    $orders = @(Import-Csv "data/processed/orders_clean.csv" | Select-Object -First 2)
    if ($orders.Count -lt 2) {
        throw "Expected at least two cleaned orders in data/processed/orders_clean.csv"
    }

    foreach ($row in $orders) {
        $orderRequest = @{
            order_id = $row.order_id
            customer_id = $row.customer_id
            order_date = $row.order_date
            order_hour = [int]$row.order_hour
            city = $row.city
            city_tier = $row.city_tier
            cuisine_category = $row.cuisine_category
            membership_level = $row.membership_level
            payment_mode = $row.payment_mode
            weather = $row.weather
            items_count = [int]$row.items_count
            order_value_inr = [double]$row.order_value_inr
            delivery_distance_km = [double]$row.delivery_distance_km
            promised_eta_min = [int]$row.promised_eta_min
            actual_delivery_min = [int]$row.actual_delivery_min
            restaurant_rating = [double]$row.restaurant_rating
            customer_age = [double]$row.customer_age
            customer_tenure_days = [int]$row.customer_tenure_days
            orders_last_90d = [int]$row.orders_last_90d
            avg_order_value_inr = [double]$row.avg_order_value_inr
            is_high_value_order = [System.Convert]::ToBoolean($row.is_high_value_order)
        }
        $results.Add((Invoke-LoggedPost "/predict-risk" $orderRequest))
    }
    $results.Add((Invoke-LoggedPost "/predict-risk" @{ customer_id = "invalid" }))

    $results.Add((Invoke-LoggedPost "/triage" @{ text = "My food arrived cold and spilled" }))
    $results.Add((Invoke-LoggedPost "/triage" @{ text = "My UPI payment failed" }))
    $results.Add((Invoke-LoggedPost "/triage" @{ text = " " }))

    $results.Add((Invoke-LoggedPost "/ask" @{ message = "My name is Aarav from Pune."; session_id = "api-log" }))
    $results.Add((Invoke-LoggedPost "/ask" @{ message = "What city am I from?"; session_id = "api-log" }))
    $results.Add((Invoke-LoggedPost "/ask" @{ message = " "; session_id = "api-log" }))

    $lines = [System.Collections.Generic.List[string]]::new()
    $lines.Add("## Endpoint request and response examples")
    foreach ($path in @("/predict-risk", "/triage", "/ask")) {
        $lines.Add("")
        $lines.Add("### ``$path``")
        $endpointResults = @($results | Where-Object Path -eq $path)
        for ($i = 0; $i -lt $endpointResults.Count; $i++) {
            $item = $endpointResults[$i]
            $label = if ($item.Status -ge 400) { "Invalid request" } else { "Request" }
            $lines.Add("")
            $requestHeading = "**$label $($i + 1) - HTTP $($item.Status), $($item.Milliseconds) ms**"
            $lines.Add($requestHeading)
            $lines.Add("")
            $lines.Add("Request JSON:")
            $lines.Add('```json')
            $lines.Add((ConvertTo-Json -InputObject $item.Request -Depth 20))
            $lines.Add('```')
            $lines.Add("")
            $lines.Add("Response JSON:")
            $lines.Add('```json')
            $lines.Add((ConvertTo-Json -InputObject $item.Response -Depth 30))
            $lines.Add('```')
        }
    }

    $apiLogPath = Join-Path $projectRoot "docs/api_log.md"
    $existing = [System.IO.File]::ReadAllText($apiLogPath, [System.Text.Encoding]::UTF8)
    $batchSection = [regex]::Match($existing, '(?s)## Batch versus real-time risk prediction\s*.*$')
    if (-not $batchSection.Success) {
        throw "Could not find the batch performance section in docs/api_log.md"
    }
    $prefix = @"
# API and prediction performance log - Part F

## Local server

Startup command: ``.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000`` from the repository root. The requests below were sent over HTTP to the local Uvicorn server.

"@
    $updated = $prefix + ($lines -join "`n") + "`n`n" + $batchSection.Value.TrimEnd() + "`n"
    [System.IO.File]::WriteAllText($apiLogPath, $updated, [System.Text.UTF8Encoding]::new($true))
    Write-Host "Updated docs/api_log.md with nine local HTTP request/response pairs and measured timings."
}
finally {
    $client.Dispose()
}
