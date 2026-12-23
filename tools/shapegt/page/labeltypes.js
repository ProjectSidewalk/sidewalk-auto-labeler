/**
 * Label types: the only place a new kind of shape is declared.
 *
 *   id         name stored in the export (Project Sidewalk's label type name)
 *   name       shown to the rater
 *   key        shortcut that starts one (Project Sidewalk's own key for the type)
 *   colour     outline colour (Project Sidewalk's colour for the type)
 *   icon       path to the Project Sidewalk icon
 *   geometry   'polygon' (closed area) | 'polyline' (open line) | 'point'
 *   attributes {id, label, key, kind: 'flag'} or {id, label, kind: 'choice', options: ['a', ..] or [{id, label, key}, ..]};
 *              all optional to set
 *
 * Example, a new type is one entry:
 *   {id: 'Obstacle', name: 'Obstacle', key: 'o', colour: '#78B0EA', icon: 'icons/obstacle.svg', geometry: 'polygon',
 *    attributes: []}
 */
window.SHAPEGT_TYPES = [
  {id: 'Crosswalk', name: 'Crosswalk', key: 'w', colour: '#FABF1C', icon: 'icons/crosswalk_small.svg', geometry: 'polygon',
   attributes: [
     {id: 'faded', label: 'Faded paint', key: '1', kind: 'flag'},
     {id: 'partly hidden', label: 'Partly hidden', key: '2', kind: 'flag'},
     {id: 'extent unsure', label: 'Extent unsure', key: '3', kind: 'flag'},
     {id: 'style', label: 'Style', kind: 'choice', options: [
       {id: 'zebra_ladder', label: 'Zebra / ladder', key: '4'}, {id: 'two_lines', label: 'Two lines', key: '5'},
       {id: 'brick_coloured', label: 'Brick / coloured', key: '6'}]},
   ]},
];

/** Shown only with ?demo=1 in the address: proof that other shapes are a config entry, not for rating. */
window.SHAPEGT_DEMO_TYPES = [
  {id: 'NoSidewalk', name: 'Missing sidewalk', key: 'k', colour: '#BE87D8', icon: 'icons/sidewalkNeeded_small.svg',
   geometry: 'polyline', attributes: [{id: 'ends out of view', label: 'Ends out of view', key: '1', kind: 'flag'}]},
  {id: 'SurfaceProblem', name: 'Surface problem', key: 's', colour: '#F68D3E', icon: 'icons/surfaceProblem_small.svg',
   geometry: 'polygon', attributes: [{id: 'severity', label: 'Severity', kind: 'choice', options: ['low', 'medium', 'high']}]},
  {id: 'Signal', name: 'Pedestrian signal', key: 'p', colour: '#63C0AB', icon: 'icons/pedestrianSignal_small.svg',
   geometry: 'point', attributes: []},
];
