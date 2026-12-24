#!/usr/bin/env bash
# 在本机终端运行。只管理本次建立的 SSH 隧道，不切换网络。
set -eu
cd "$(dirname "$0")"
# 按控制/相机协议配对，不根据机器狗编号猜测服务端版本。
unset PYTHONPATH
detect_protocol() {
    # 直接请求本机隧道，仅读取状态响应头，无需先加载某个版本的 SDK。
    python3 -I -B - <<'PY'
import http.client
import sys

conn = http.client.HTTPConnection("127.0.0.1", 18080, timeout=5)
try:
    conn.request("GET", "/api/status")
    response = conn.getresponse()
    if response.status != 200:
        sys.exit(f"读取机器狗状态失败，HTTP {response.status}")
    control = response.getheader("X-Lite3-Dev-Protocol", "")
    camera = response.getheader("X-Lite3-Camera-Protocol", "")
    if not control.isdecimal() or not camera.isdecimal():
        sys.exit(f"协议响应头缺失或异常，控制={control!r}，相机={camera!r}")
    print(f"{control}/{camera}")
except (OSError, http.client.HTTPException) as error:
    sys.exit(f"无法读取协议，请检查 SSH 隧道和机器狗服务。{error}")
finally:
    conn.close()
PY
}

select_sdk() {
    local protocol=$1 expected actual
    case "$protocol" in
        15/3) py=.venv-lite3/bin/python; expected=1.0.0 ;;
        14/2) py=.venv-lite3-014/bin/python; expected=0.14.0 ;;
        *) echo "没有匹配控制/相机协议 $protocol 的 SDK，已退出。" >&2; exit 1 ;;
    esac
    actual=$("$py" -B -c 'import lite3.sdk as s; print(s.__version__, s.PROTOCOL_VERSION + "/" + s.CAMERA_PROTOCOL_VERSION)')
    if [[ "$actual" != "$expected $protocol" ]]; then
        echo "$py 需要 SDK $expected 协议 $protocol，实际为 $actual。" >&2
        exit 1
    fi
    echo "控制/相机协议 $protocol → SDK $expected ($py)"
}

# 离线测试在检查 Wi-Fi 和建立隧道之前退出，可在没有机器狗时运行。
if [[ ${1:-} == test ]]; then
    for protocol in 15/3 14/2; do
        select_sdk "$protocol"
        "$py" -B -m unittest -vb test_gauge_detector test_live_gauge test_live_obstacle test_dog_posture test_hold_gauge test_reset_estop
    done
    exit 0
fi
if [[ $# != 0 ]]; then echo '用法：./lite3.sh 或 ./lite3.sh test'; exit 2; fi

# 本机配置放在仓库外，每行一个 Bash 变量。示例：
# wifi_iface=wlan0
# ssid_a='Robot-A'
# robot_a=alpha
# ssid_b='Robot-B'
# robot_b=beta
# jump_host=robot-gateway
# target_host=robot-computer
config="$HOME/.config/lite3/launcher.conf"
if [[ ! -r "$config" ]]; then
    echo "请按 lite3.sh 中的示例创建本机配置：$config" >&2
    exit 1
fi
source "$config"

# 读取实际连接的 SSID，避免把附近可见的另一台机器狗当作当前目标。
ssid=$(nmcli -t -f IN-USE,SSID device wifi list ifname "$wifi_iface" --rescan no | sed -n 's/^\*://p')
case "$ssid" in
    "$ssid_a") robot="$robot_a" ;;
    "$ssid_b") robot="$robot_b" ;;
    *) echo "当前 Wi-Fi：${ssid:-未连接}。请连接 $ssid_a 或 $ssid_b。"; exit 1 ;;
esac

# 两台机器狗复用相同的内网地址。两跳 SSH 都必须使用当前机器狗的专用记录。
known_hosts="~/.ssh/known_hosts_lite3_$robot"
echo "当前机器狗：$ssid，主机密钥记录：$known_hosts"
echo '首次连接时请分别核对跳板机和感知机指纹，确认匹配后再输入 yes。'

# 每次启动使用独立的 SSH 控制套接字，退出时只关闭本次连接。
tmp=$(mktemp -d)
cleanup() {
    if [[ -S "$tmp/master" ]]; then
        ssh -S "$tmp/master" -O exit "$target_host" || true
    fi
    rmdir "$tmp"
}
trap cleanup EXIT
echo '请依次输入跳板机和感知机密码，输入时不回显。请保持本终端打开。'
# 通过跳板机把本机 18080 转发到感知机 8080，转发失败时不进入菜单。
ssh -fNT -o "UserKnownHostsFile=$known_hosts" -o StrictHostKeyChecking=ask -o ExitOnForwardFailure=yes \
    -o "ProxyCommand=ssh -o ConnectTimeout=10 -o UserKnownHostsFile=$known_hosts -o StrictHostKeyChecking=ask -W %h:%p $jump_host" \
    -o ConnectTimeout=70 -S "$tmp/master" -M -L 127.0.0.1:18080:127.0.0.1:8080 "$target_host"

protocol=$(detect_protocol)
select_sdk "$protocol"

while ssh -S "$tmp/master" -O check "$target_host" 2>/dev/null; do
    printf '\n[%s] 1 状态查询    2 进入站立巡检模式（真实动作）\n' "$robot"
    echo 'm 保存当前机械臂高位（只读采样）    c 相机自检    v 相机预览    r 急停复位    q 退出'
    echo 'd D435i 三方向测距与避障建议预览（只读）'
    read -r -p '选择 > ' choice || exit 0
    case "$choice" in
        1) args=(dog_posture.py --status) ;;
        2) args=(hold_gauge.py --robot "$robot") ;;
        m) args=(hold_gauge.py --robot "$robot" --save-home) ;;
        c) args=(live_gauge.py --check) ;;
        d) args=(live_obstacle.py --show) ;;
        v)
            read -r -p '预览 60 秒：1 机械臂    2 广角（其他键返回） > ' source_id || exit 0
            case "$source_id" in
                1) camera=arm ;;
                2) camera=wide_angle ;;
                *) continue ;;
            esac
            args=(live_gauge.py --camera "$camera" --seconds 60 --show) ;;
        r) args=(reset_estop.py) ;;
        q) exit 0 ;;
        *) continue ;;
    esac
    "$py" -B -u "${args[@]}" || echo '本轮未完成，请查看上方信息。'
done
echo 'SSH 隧道已断开，请检查 Wi-Fi 后重新启动。'
exit 1
