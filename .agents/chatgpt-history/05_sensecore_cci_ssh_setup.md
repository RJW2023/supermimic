# 配置 SenseCore CCI SSH

- **Thread ID**: `01a20c99-9bda-7320-8bac-e72ddc08566f`
- **归属 Supermimic 项目**: 是
- **工作目录 (CWD)**: `/home/lkc/supermimic`
- **时间范围**: 2026-11-24 16:08:44 +08:00 ~ 2026-11-24 16:22:05 +08:00
- **轮次统计**: 2 条用户消息，2 条助手最终回复
- **概要**: 本机到 SenseCore CCI 云容器实例（sensecore-cci-10058）的 ED25519 SSH 密钥生成、authorized_keys 替换及代理反向转发配置。

---

## Turn 1 · User (2026-11-24 16:08:44 +08:00)

[SenseCore-商汤大装置-云容器实例](https://console.sensecore.cn/cn-sh-01/cci/app/create?workspace=%2Fsubscriptions%2F0197ee17-b6eb-7846-b2b4-a77c5f509b92%2FresourceGroups%2Fdefault%2Fzones%2Fcn-sh-01z%2Fworkspaces%2Fshare-space) 
我要设置集群CCI实例的ssh连接，以下是我在另一台本地电脑上的设置，包括CCI的启动命令和ssh配置。根据这些配置告诉我如何在这台电脑上配置ssh key，以及要替换掉之前设置的哪些内容。端口还使用10058。

CCI启动命令：
apt-get update\
apt install openssh-server -y\
service ssh start\
\
mkdir -p \~/.ssh\
chmod 700 \~/.ssh\
touch \~/.ssh/authorized_keys\
\
echo ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJGrHoidHeCoOOr9/aSYCkKucVCE+ypt1LDKgLrn+7QV 260010058@RJ-ThinkStation >> \~/.ssh/authorized_keys\
chmod 600 \~/.ssh/authorized_keys\
\
\#设置网络请求端口\
echo export http_proxy="http\://127.0.0.1:17897" >> \~/.bashrc\
echo export https_proxy="http\://127.0.0.1:17897" >> \~/.bashrc\
\
tail -f /dev/null

ssh配置：
Host sensecore-cci-10058
HostName 118.145.32.161
User root
Port 10058
IdentityFile \~/.ssh/cci_260010058
IdentitiesOnly yes
ServerAliveInterval 30
ServerAliveCountMax
TCPKeepAlive yes
RemoteForward 127.0.0.1:17897 127.0.0.1:7897

### Assistant (2026-11-24 16:10:20 +08:00)

**这台电脑用一把新的 ED25519 密钥，SSH 仍连 `root@118.145.32.161:10058`。** 我核对了 CCI 创建页，公网映射已填为 **TCP `10058` → 容器 `22`**，所选公网 IP 是 `118.145.32.161`。 [SenseCore 公网 IP 列表](https://console.sensecore.cn/cn-sh-01/eip/list)

### 1. 在这台电脑生成密钥

我检查过，下面的文件名当前可用。`ssh-keygen` 会提示你为私钥设置口令。

```bash
ssh-keygen -t ed25519 -a 64 -f /home/lkc/.ssh/cci_10058 -C "lkc-cci-10058"
cat /home/lkc/.ssh/cci_10058.pub
```

复制 `cat` 输出的**完整一行**。带 `.pub` 的文件是公钥，交给 CCI。私钥 `/home/lkc/.ssh/cci_10058` 留在本机。

### 2. 在 CCI 启动命令里换公钥

找到写入 `authorized_keys`、末尾带 `260010058@RJ-ThinkStation` 的那一行，替换为下面这一行，并把单引号里的占位文字换成刚复制的完整公钥。

```bash
printf '%s\n' '粘贴完整的 ssh-ed25519 公钥行' >> ~/.ssh/authorized_keys
```

如果旧电脑也要继续登录，就保留旧公钥，在下一行追加新公钥。若 CCI 已经在运行，可以在容器终端直接追加公钥，并同步更新启动命令，供下次启动使用。

### 3. 在这台电脑新增 SSH 配置

当前 [SSH 配置](/home/lkc/.ssh/config) 里没有 `sensecore-cci-10058`，在文件末尾加入：

```sshconfig
Host sensecore-cci-10058
    HostName 118.145.32.161
    User root
    Port 10058
    IdentityFile /home/lkc/.ssh/cci_10058
    IdentitiesOnly yes
    ServerAliveInterval 30
    ServerAliveCountMax 3
    TCPKeepAlive yes
    RemoteForward 127.0.0.1:17897 127.0.0.1:7897
```

`IdentityFile` 指向刚生成的私钥。旧配置里的 `ServerAliveCountMax` 缺少数值，这里补为 `3`。我也确认了本机代理在 `127.0.0.1:7897` 监听，因此上面的反向转发可以继续配合 CCI `.bashrc` 里的 `127.0.0.1:17897` 使用。

CCI 启动后，运行 `ssh sensecore-cci-10058`。如果连接超时，先检查这台电脑的公网出口 IP 是否在该 EIP 的访问白名单里，控制台显示白名单已启用。 [SenseCore 公网 IP 列表](https://console.sensecore.cn/cn-sh-01/eip/list)

## Turn 2 · User (2026-11-24 16:21:59 +08:00)

公钥输出为ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICh8DBH6p9z+U2SWotlxeSxvf6MRlOO6Wzy+HJq0/dyv lkc-cci-10058，替换后的是echo ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICh8DBH6p9z+U2SWotlxeSxvf6MRlOO6Wzy+HJq0/dyv lkc-cci-10058 >> ~/.ssh/authorized_keys吗？

### Assistant (2026-11-24 16:22:05 +08:00)

对。在 **CCI 启动命令**里，把原来写入旧公钥的那一行替换为：

```bash
echo 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICh8DBH6p9z+U2SWotlxeSxvf6MRlOO6Wzy+HJq0/dyv lkc-cci-10058' >> ~/.ssh/authorized_keys
```

你写的不带引号的版本也能用。`>>` 会把公钥追加到文件末尾。如果旧电脑也要继续登录，就保留旧公钥那一行，再加上这一行。

