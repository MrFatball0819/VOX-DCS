local Window = require("Window")
local Static = require("Static")
local Skin = require("Skin")
local socket = require("socket")

local host = "127.0.0.1"
local port = 47871
local event = "VOX_DCS_UNMATCHED_V1"
local acknowledgement = "VOX_DCS_SHOWN_V1"
local listener
local window
local hide_at

local function close_listener()
    if listener then
        listener:close()
        listener = nil
    end
end

local function hide_window()
    if window then
        window:setVisible(false)
    end
    hide_at = nil
end

local function start_listener()
    local udp, create_error = socket.udp()
    if not udp then
        log.write("VOX-DCS", log.ERROR, "Notification socket: " .. tostring(create_error))
        return
    end
    local timeout_ok, timeout_error = udp:settimeout(0)
    if not timeout_ok then
        log.write("VOX-DCS", log.ERROR, "Notification socket timeout: " .. tostring(timeout_error))
        udp:close()
        return
    end
    local ok, bind_error = udp:setsockname(host, port)
    if not ok then
        log.write("VOX-DCS", log.ERROR, "Notification socket bind: " .. tostring(bind_error))
        udp:close()
        return
    end
    listener = udp
end

local hooks = {}

function hooks.onSimulationStart()
    window = Window.new(30, 80, 600, 45)
    window:setSkin(Skin.windowSkinChatMin())
    window:setHasCursor(false)
    local label = Static.new("VOX-DCS - Command not recognized. Please try again.")
    label:setBounds(5, 5, 590, 35)
    window:insertWidget(label)
    window:setVisible(false)
    start_listener()
end

function hooks.onSimulationFrame()
    if window and hide_at and DCS.getRealTime() >= hide_at then
        hide_window()
    end
    if not listener or not window then
        return
    end
    for _ = 1, 4 do
        local message, address, sender_port = listener:receivefrom(128)
        if not message then
            if address ~= "timeout" then
                log.write("VOX-DCS", log.ERROR, "Notification receive: " .. tostring(address))
                close_listener()
            end
            break
        end
        if message == event and address == host then
            window:setVisible(true)
            hide_at = DCS.getRealTime() + 4
            local sent, send_error = listener:sendto(acknowledgement, address, sender_port)
            if not sent then
                log.write("VOX-DCS", log.ERROR, "Notification acknowledgement: " .. tostring(send_error))
            end
        end
    end
end

function hooks.onSimulationPause()
    close_listener()
    hide_window()
end

function hooks.onSimulationResume()
    if window and not listener then
        start_listener()
    end
end

function hooks.onSimulationStop()
    close_listener()
    hide_window()
    if window then
        window:destroy()
    end
    window = nil
end

DCS.setUserCallbacks(hooks)
