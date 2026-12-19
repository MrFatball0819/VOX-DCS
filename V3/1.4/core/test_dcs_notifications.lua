local now, callbacks = 0, nil
local pending, replies, sockets = {}, {}, {}
local receive_calls = 0
local windows = {}
local label_skin

package.preload.Window = function()
    return {new = function(x, y, width, height)
        local window = {
            visible = false,
            destroyed = false,
            bounds = {x, y, width, height},
        }
        function window:setSkin(_) end
        function window:setHasCursor(_) end
        function window:insertWidget(_) end
        function window:setVisible(value) self.visible = value end
        function window:destroy() self.destroyed = true end
        table.insert(windows, window)
        return window
    end}
end
package.preload.Static = function()
    return {new = function()
        return {
            setBounds = function() end,
            setSkin = function(_, skin) label_skin = skin end,
        }
    end}
end
package.preload.Skin = function()
    return {
        windowSkinChatMin = function() return {} end,
        staticSkin = function()
            return {skinData = {states = {released = {{text = {horzAlign = {}}}}}}}
        end,
    }
end
package.preload.Size = function()
    return {new = function(width, height) return {width, height} end}
end
local screen_width = 1920
package.preload.dxgui = function()
    return {GetScreenSize = function() return screen_width, 1080 end}
end
package.preload.socket = function()
    return {udp = function()
        local udp = {}
        table.insert(sockets, udp)
        function udp:settimeout(_) return 1 end
        function udp:setsockname(host, port)
            assert(host == "127.0.0.1" and port == 47871)
            return 1
        end
        function udp:receivefrom(_)
            receive_calls = receive_calls + 1
            local message = table.remove(pending, 1)
            if message then return message, "127.0.0.1", 12345 end
            return nil, "timeout"
        end
        function udp:sendto(message, _, _)
            table.insert(replies, message)
            return #message
        end
        function udp:close() self.closed = true end
        return udp
    end}
end
DCS = {
    setUserCallbacks = function(value) callbacks = value end,
    getRealTime = function() return now end,
}
log = {ERROR = 1, write = function(_, _, message) error(message) end}

dofile(arg[1])
callbacks.onSimulationStart()
assert(#windows == 0)
table.insert(pending, "unexpected")
callbacks.onSimulationFrame()
assert(#windows == 0 and #replies == 0)
table.insert(pending, "VOX_DCS_UNMATCHED_V1")
local calls_before = receive_calls
now = 1 / 72
callbacks.onSimulationFrame()
assert(#windows == 0 and receive_calls == calls_before)
now = 1 / 36 + 0.001
callbacks.onSimulationFrame()
assert(#windows == 1 and windows[1].visible and replies[1] == "VOX_DCS_SHOWN_V1")
assert(windows[1].bounds[1] == 660 and windows[1].bounds[2] == 160)
local text_skin = label_skin.skinData.states.released[1].text
assert(text_skin.color == "0xff2020ff" and text_skin.shadowColor == "0x000000ff")
assert(text_skin.horzAlign.type == "center")
now = 0.1
table.insert(pending, "VOX_DCS_UNMATCHED_V1")
callbacks.onSimulationFrame()
assert(#windows == 1 and #replies == 2)
now = 4.05
callbacks.onSimulationFrame()
assert(windows[1].visible and not windows[1].destroyed)
now = 4.1
callbacks.onSimulationFrame()
assert(not windows[1].visible and windows[1].destroyed)
callbacks.onSimulationPause()
assert(sockets[1].closed and #windows == 1)
callbacks.onSimulationResume()
assert(#sockets == 2)
screen_width = 2560
table.insert(pending, "VOX_DCS_UNMATCHED_V1")
callbacks.onSimulationFrame()
assert(#windows == 2 and windows[2].visible and #replies == 3)
assert(windows[2].bounds[1] == 980 and windows[2].bounds[2] == 160)
calls_before = receive_calls
for frame = 1, 72 do
    now = 4.1 + frame / 72
    callbacks.onSimulationFrame()
end
assert(receive_calls - calls_before <= 36)
callbacks.onSimulationPause()
assert(sockets[2].closed and windows[2].destroyed)
callbacks.onSimulationResume()
assert(#sockets == 3)
table.insert(pending, "VOX_DCS_UNMATCHED_V1")
callbacks.onSimulationFrame()
assert(#windows == 3 and windows[3].visible)
callbacks.onSimulationStop()
assert(windows[3].destroyed and sockets[3].closed)
callbacks.onSimulationResume()
assert(#sockets == 3)
print("DCS notification hook tests passed")
