# Vue 3 + TypeScript engineering notes

## Component input and event contracts

在 `<script setup>` 中使用 `defineProps` 为组件声明入参，用 `defineEmits` 约束组件事件的名称和 payload。子组件通过事件向父组件提交修改，父组件持有状态。用 `withDefaults` 给可选标量属性设置默认值。

```vue
<script setup lang="ts">
const props = withDefaults(defineProps<{ limit?: number }>(), { limit: 5 })
const emit = defineEmits<{ select: [id: string] }>()
</script>
```

| 接口 | 数据方向 |
| --- | --- |
| Props | Parent → child |
| Emits | Child → parent |

## Fetch state and type narrowing

Represent fetch state as a discriminated union with a literal `status` field. TypeScript uses that field for type narrowing, so the success branch can read `items` while the error branch reads `message`. Keep a single state value to prevent stale success data from appearing under an error banner.

```ts
type State =
  | { status: 'loading' }
  | { status: 'ready'; items: Note[] }
  | { status: 'error'; message: string }

const state = ref<State>({ status: 'loading' })
```

| Status | Payload |
| --- | --- |
| loading | None |
| ready | items |
| error | message |

## Stable identity in lists

在可排序的表单列表中，用数据库 ID 作为 `v-for` 的 `:key`。数组下标会随插入和拖拽改变，Vue 可能复用原位置上的输入框状态。临时新增项可在创建时分配客户端 ID。

```vue
<NoteRow
  v-for="note in notes"
  :key="note.id"
  :note="note"
/>
```

| 候选键 | 可排序列表 |
| --- | --- |
| 持久化或客户端 ID | 保持条目身份 |
| 数组下标 | 对应当前位置 |

## Separate type checking from bundling

Run `vue-tsc --noEmit` in CI to catch template type errors. Vite transforms and bundles the application. Keep the check and build as separate commands so a failing type check is visible in its own step.

```sh
npm exec vue-tsc -- --noEmit
npm run build
```

| Step | Output |
| --- | --- |
| Type check | Template and script diagnostics |
| Build | Deployable dist directory |
