local Window = require("Window")
local Static = require("Static")
local Skin = require("Skin")
local Size = require("Size")
local dxgui = require("dxgui")
local socket = require("socket")

local host = "127.0.0.1"
local port = 47871
local event = "VOX_DCS_UNMATCHED_V1"
local acknowledgement = "VOX_DCS_SHOWN_V1"
local poll_interval = 1 / 36
local listener
local window
local hide_at
local last_poll
local mission_active = false

local function close_listener()
    if listener then
        listener:close()
        listener = nil
    end
    last_poll = nil
end

local function destroy_window()
    if window then
        window:setVisible(false)
        window:destroy()
        window = nil
    end
    hide_at = nil
end

local function show_window()
    if not window then
        local screen_width = dxgui.GetScreenSize()
        window = Window.new(math.floor((screen_width - 600) / 2), 160, 600, 45)
        window:setSkin(Skin.windowSkinChatMin())
        window:setHasCursor(false)
        local label = Static.new("VOX-DCS - Command not recognized. Please try again.")
        local label_skin = Skin.staticSkin()
        local text_skin = label_skin.skinData.states.released[1].text
        text_skin.color = "0xff2020ff"
        text_skin.shadowColor = "0x000000ff"
        text_skin.shadowOffset = Size.new(1, 1)
        text_skin.horzAlign.type = "center"
        label:setSkin(label_skin)
        label:setBounds(5, 5, 590, 35)
        window:insertWidget(label)
    end
    window:setVisible(true)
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
    mission_active = true
    start_listener()
end

function hooks.onSimulationFrame()
    local now = DCS.getRealTime()
    if window and hide_at and now >= hide_at then
        destroy_window()
    end
    if not listener then
        return
    end
    if last_poll and now - last_poll < poll_interval then
        return
    end
    last_poll = now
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
            show_window()
            hide_at = now + 4
            local sent, send_error = listener:sendto(acknowledgement, address, sender_port)
            if not sent then
                log.write("VOX-DCS", log.ERROR, "Notification acknowledgement: " .. tostring(send_error))
            end
        end
    end
end

function hooks.onSimulationPause()
    close_listener()
    destroy_window()
end

function hooks.onSimulationResume()
    if mission_active and not listener then
        start_listener()
    end
end

function hooks.onSimulationStop()
    mission_active = false
    close_listener()
    destroy_window()
end

DCS.setUserCallbacks(hooks)
