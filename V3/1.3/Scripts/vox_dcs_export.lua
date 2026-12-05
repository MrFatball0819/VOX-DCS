-- Vox-DCS-Jester Clean Export Script

local export_interval = export_interval or 0.5

local socket = require("socket")
local previous_lua_export_start = LuaExportStart or PrevLuaExportStart
local previous_lua_export_before_next_frame = LuaExportBeforeNextFrame or PrevLuaExportBeforeNextFrame
local previous_lua_export_stop = LuaExportStop or PrevLuaExportStop
local udp_socket = nil
local tcp_socket = nil
local tcp_connecting = false
local tcp_connected = false
local last_export_time = 0
local last_tcp_attempt = 0
local last_tcp_probe = 0
local export_error_reported = false
local mission_start_pending = false

local function run_previous_export_hook(hook)
    if type(hook) == "function" then
        pcall(hook)
    end
end

local function report_export_error(error_message)
    if export_error_reported then
        return
    end
    export_error_reported = true
    print("[VOX-DCS] Telemetry exporter error: " .. tostring(error_message))
end

local function close_tcp_socket()
    if tcp_socket then
        tcp_socket:close()
        tcp_socket = nil
    end
    tcp_connecting = false
    tcp_connected = false
    tcp_receive_buffer = ""
end

local tcp_receive_buffer = ""

local function handle_incoming_tcp_commands()
    if not tcp_connected or not tcp_socket then
        return
    end

    while true do
        local chunk, err, partial = tcp_socket:receive(1024)
        local data = chunk or partial
        if data and #data > 0 then
            tcp_receive_buffer = tcp_receive_buffer .. data
            while true do
                local nl_pos = string.find(tcp_receive_buffer, "\n")
                if not nl_pos then break end
                local line = string.sub(tcp_receive_buffer, 1, nl_pos - 1)
                tcp_receive_buffer = string.sub(tcp_receive_buffer, nl_pos + 1)
                line = string.gsub(line, "\r", "")

                local cmd, val = string.match(line, "^CMD:(%d+):([%-%d%.]+)")
                if cmd and val then
                    local cmd_num = tonumber(cmd)
                    local val_num = tonumber(val)
                    if cmd_num and val_num then
                        if LoSetCommand then
                            pcall(LoSetCommand, cmd_num, val_num)
                        end
                        local proxy_dev = GetDevice(1)
                        if proxy_dev and proxy_dev.performClickableAction then
                            pcall(function() proxy_dev:performClickableAction(cmd_num, val_num, false) end)
                        end
                    end
                end
            end
        else
            if err == "closed" then
                close_tcp_socket()
            end
            break
        end
    end
end

local function send_tcp_probe(now)
    local sent = tcp_socket:send("PING\n")
    if sent ~= 5 then
        close_tcp_socket()
        return
    end
    last_tcp_probe = now
end

local function update_tcp_probe()
    local now = socket.gettime()

    if tcp_socket then
        if tcp_connecting then
            local _, writable = socket.select({}, { tcp_socket }, 0)
            if #writable > 0 then
                local peer = tcp_socket:getpeername()
                if peer then
                    tcp_connecting = false
                    tcp_connected = true
                else
                    close_tcp_socket()
                end
            end
        end

        if tcp_connected and now - last_tcp_probe >= 2 then
            send_tcp_probe(now)
        end
        return
    end

    if now - last_tcp_attempt < 2 then
        return
    end
    last_tcp_attempt = now

    tcp_socket = socket.tcp()
    tcp_socket:settimeout(0)
    local connected, err = tcp_socket:connect("127.0.0.1", 7889)
    if connected or err == "already connected" then
        tcp_connected = true
        send_tcp_probe(now)
    elseif err == "timeout" then
        tcp_connecting = true
    else
        close_tcp_socket()
    end
end

function LuaExportStart()
    run_previous_export_hook(previous_lua_export_start)
    mission_start_pending = true
    last_export_time = 0
    local ok, error_message = pcall(function()
        udp_socket = socket.udp()
        udp_socket:settimeout(0)
    end)
    if not ok then
        report_export_error(error_message)
    end
end

-- Helper function to fetch a batch of argument values
local function fetch_arguments(device, arg_table)
    local results = {}
    for key, arg_id in pairs(arg_table) do
        results[key] = device:get_argument_value(arg_id) or 0.0
    end
    return results
end

local function export_vox_telemetry()
    update_tcp_probe()

    local current_time = LoGetModelTime()
    if (current_time - last_export_time) < export_interval then
        return
    end
    last_export_time = current_time

    local self_data = LoGetSelfData()
    if not self_data or not self_data.Name or not string.find(self_data.Name, "F%-14") then 
        return 
    end

    local main_panel = GetDevice(0)
    if not main_panel or type(main_panel.get_argument_value) ~= "function" then 
        return 
    end

    -- Define argument mappings cleanly (light removed)
    local modes_map = { ldg = 1011, ag = 1012, aa = 1013, cruise = 1014, to = 1015 }
    local nav_map = { tacan = 1002, dest = 1003, awl = 1004, vic = 1005, man = 1006 }
    local master_arm_map = { cover = 1046, switch = 1047 }
    local radar_track_map = { ant_trk = 11503, rdrot = 11504, satrk = 9370, jat = 11505, irot = 11506, tid_trackhold = 6125 }
    local radar_modes_map = {
        psrch = 10, tws_man = 11, tws_auto = 12, rws = 13, pdsrch = 14, pstt = 15, pdstt = 9916,
        light_tws_auto = 6118, light_tws_man = 6119, light_rws = 6117, light_pdsearch = 6116,
        light_pstt = 6115, light_pdstt = 6114, light_psearch = 6120
    }
    local tid_map = { mode = 2005, range = 2006 }
    local datalink_map = { mode = 413 }

    local modes = fetch_arguments(main_panel, modes_map)
    local nav = fetch_arguments(main_panel, nav_map)
    local master_arm = fetch_arguments(main_panel, master_arm_map)
    local radar_track = fetch_arguments(main_panel, radar_track_map)
    local radar_modes = fetch_arguments(main_panel, radar_modes_map)
    local tid = fetch_arguments(main_panel, tid_map)
    local datalink = fetch_arguments(main_panel, datalink_map)
    local rio_device = GetDevice("RIO")
    local rio_radar_mode = 0
    if rio_device and type(rio_device.get_argument_value) == "function" then
        rio_radar_mode = rio_device:get_argument_value(6102) or 0
    end

    local payload = string.format(
        '{"aircraft":"%s","time":%.2f,"mission_start":%s,"modes":{"ldg":%.2f,"ag":%.2f,"aa":%.2f,"cruise":%.2f,"to":%.2f},"nav":{"tacan":%.2f,"dest":%.2f,"awl":%.2f,"vic":%.2f,"man":%.2f},"master_arm":{"cover":%.2f,"switch":%.2f},"ant_trk":%.4f,"rdrot":%.4f,"satrk":%.4f,"jat":%.4f,"irot":%.4f,"tid_trackhold":%.4f,"datalink_mode":%.2f,"radar_modes":{"rio_mode":%.3f,"psrch":%.2f,"tws_man":%.2f,"tws_auto":%.2f,"rws":%.2f,"pdsrch":%.2f,"pstt":%.2f,"pdstt":%.2f,"light_tws_auto":%.2f,"light_tws_man":%.2f,"light_rws":%.2f,"light_pdsearch":%.2f,"light_pstt":%.2f,"light_pdstt":%.2f,"light_psearch":%.2f},"tid":{"mode":%.2f,"range":%.2f}}',
        self_data.Name,
        current_time,
        mission_start_pending and "true" or "false",
        modes.ldg, modes.ag, modes.aa, modes.cruise, modes.to,
        nav.tacan, nav.dest, nav.awl, nav.vic, nav.man,
        master_arm.cover, master_arm.switch,
        radar_track.ant_trk, radar_track.rdrot, radar_track.satrk, radar_track.jat, radar_track.irot, radar_track.tid_trackhold,
        datalink.mode,
        rio_radar_mode,
        radar_modes.psrch, radar_modes.tws_man, radar_modes.tws_auto, radar_modes.rws, radar_modes.pdsrch, radar_modes.pstt, radar_modes.pdstt,
        radar_modes.light_tws_auto, radar_modes.light_tws_man, radar_modes.light_rws, radar_modes.light_pdsearch,
        radar_modes.light_pstt, radar_modes.light_pdstt, radar_modes.light_psearch,
        tid.mode, tid.range
    )

    if udp_socket then
        local sent = udp_socket:sendto(payload, "127.0.0.1", 7788)
        if sent then
            mission_start_pending = false
        end
    end
end

function LuaExportBeforeNextFrame()
    run_previous_export_hook(previous_lua_export_before_next_frame)
    pcall(handle_incoming_tcp_commands)
    local ok, error_message = pcall(export_vox_telemetry)
    if not ok then
        report_export_error(error_message)
    end
end

function LuaExportStop()
    run_previous_export_hook(previous_lua_export_stop)
    pcall(function()
        if udp_socket then
            udp_socket:close()
            udp_socket = nil
        end
        close_tcp_socket()
    end)
end