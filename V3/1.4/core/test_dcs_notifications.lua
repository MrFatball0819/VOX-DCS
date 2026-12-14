local now, callbacks = 0, nil
local pending, replies, sockets = {}, {}, {}
local window = {visible = false, destroyed = false}
function window:setSkin(_) end
function window:setHasCursor(_) end
function window:insertWidget(_) end
function window:setVisible(value) self.visible = value end
function window:destroy() self.destroyed = true end

package.preload.Window = function()
    return {new = function() return window end}
end
package.preload.Static = function()
    return {new = function() return {setBounds = function() end} end}
end
package.preload.Skin = function()
    return {windowSkinChatMin = function() return {} end}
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
assert(not window.visible)
table.insert(pending, "unexpected")
callbacks.onSimulationFrame()
assert(not window.visible and #replies == 0)
table.insert(pending, "VOX_DCS_UNMATCHED_V1")
callbacks.onSimulationFrame()
assert(window.visible and replies[1] == "VOX_DCS_SHOWN_V1")
now = 4
callbacks.onSimulationFrame()
assert(not window.visible)
callbacks.onSimulationPause()
assert(sockets[1].closed and not window.visible)
callbacks.onSimulationResume()
assert(#sockets == 2)
table.insert(pending, "VOX_DCS_UNMATCHED_V1")
callbacks.onSimulationFrame()
assert(window.visible and #replies == 2)
callbacks.onSimulationStop()
assert(window.destroyed and sockets[2].closed)
print("DCS notification hook tests passed")
