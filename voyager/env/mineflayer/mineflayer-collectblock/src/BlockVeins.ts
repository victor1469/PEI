import { Bot } from 'mineflayer'

export function findFromVein (bot: Bot, block: any, maxBlocks: number, maxDistance: number, floodRadius: number): any[] {
  const targets: any[] = []
  const open: any[] = [block]
  const type = block.type
  const center = block.position

  for (let i = 0; i < maxBlocks; i++) {
    const next = open.pop()
    if (next == null) break

    targets.push(next)

    for (let x = -floodRadius; x <= floodRadius; x++) {
      for (let y = -floodRadius; y <= floodRadius; y++) {
        for (let z = -floodRadius; z <= floodRadius; z++) {
          const neighborPos = next.position.offset(x, y, z)
          if (neighborPos.manhattanDistanceTo(center) > maxDistance) continue

          const neighbor = bot.blockAt(neighborPos)
          if (neighbor == null || neighbor.type !== type) continue

          if (targets.includes(neighbor)) continue
          if (open.includes(neighbor)) continue

          open.push(neighbor)
        }
      }
    }
  }

  return targets
}
